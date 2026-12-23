"""
sweep.py — Experimental Sweeps, Manual Baselines, Multi-Core Pool & CSV Export ONLY
Holds manual baseline threshold builders (NOT mixed into uc_model.py!) plus:
  - print_grid_audit(grid)
  - run_scenario_sweep(grid)
  - run_multi_seed(grid, seeds)
  - run_param_sweeps(grid, seeds, default_cache=None)

Imports ONLY uc_model.py and algorithms.py (zero plotting, zero CLI).
"""

import collections
import concurrent.futures
import csv
import os
import time
import numpy as np

from algorithms import (
    ACO_ELITE_TOP,
    ACO_RHO,
    ACO_RHO_SWEEP,
    EPOCHS,
    EVAL_BUDGET,
    GA_KEEP_TOP,
    GA_KILL_FRAC,
    GA_PMUT,
    GA_PMUT_SWEEP,
    POP_SIZE,
    run_aco,
    run_ga,
    run_random,
)
from uc_model import (
    BASE_DIR,
    COAL_RM_MMBTU,
    GAS_T1_RM_MMBTU,
    GAS_T2_RM_MMBTU,
    HOURS,
    RESERVE_FRAC,
    RP4_BASE_GEN_RM_MWH,
    GridModel,
    actual_gso_operating_rm,
    dcut_from_b,
    dcut_from_q,
    evaluate_all_days_rm,
    evaluate_b_rm,
    evaluate_q_rm,
    q_to_bin_str,
    simulate_day,
)

# ===========================================================================
# Cross-OS Process Pool Configuration (Linux / Windows / macOS)
# Windows WaitForMultipleObjects caps ProcessPoolExecutor at 61 workers.
# ===========================================================================
_CPU_COUNT  = os.cpu_count() or 1
MAX_WORKERS = min(_CPU_COUNT, 61) if os.name == "nt" else _CPU_COUNT
_WORKER_GRID: GridModel = None


def _init_worker(grid: GridModel):
    """Receive GridModel ONCE per worker process (safe on Linux fork & Windows/macOS spawn)."""
    global _WORKER_GRID
    _WORKER_GRID = grid


def _job_run(args):
    """Top-level picklable worker for Random, GA, and ACO (including parameter sweeps)."""
    algo, seed, param = args
    if algo == "random":
        return algo, seed, param, run_random(seed, _WORKER_GRID)
    if algo == "ga":
        return algo, seed, param, run_ga(seed, _WORKER_GRID, p_mut=param)
    return algo, seed, param, run_aco(seed, _WORKER_GRID, rho=param)


def _stats(vals):
    arr = np.array(vals, dtype=float)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return float(np.min(arr)), float(np.mean(arr)), sd, float(np.max(arr))


def get_manual_baseline(grid: GridModel):
    """Build the human engineering merit-order baseline dynamically for either mode."""
    if grid.mode == "kazarlis":
        q_vec = (0, 0, 9, 9, 10, 12, 13, 14, 14, 15)
        b_vec = (0.00, 0.00, 0.60, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)
        return "Manual Guess 1", q_vec, b_vec

    # Dynamic merit ramp by Malaysian technology class (adapts automatically to CSV row count)
    class_ramps = {
        "Coal-USC": [0],
        "Coal-Sub": [0],
        "CCGT-New": [0, 0, 0, 0, 4, 5],
        "CCGT-Mid": [5, 7, 8, 9, 10],
        "Hydro":    [10, 11, 12, 12, 13, 13, 14],
        "CCGT-Old": [15],
        "Gas-Conv": [15],
        "Gas-OCGT": [15],
    }
    seen = collections.defaultdict(int)
    q_list = []
    for u in grid.units:
        ramp = class_ramps[u.gen_class]
        q_list.append(ramp[min(seen[u.gen_class], len(ramp) - 1)])
        seen[u.gen_class] += 1
    q_vec = tuple(q_list)
    b_vec = tuple(q / 15.0 for q in q_vec)
    return "Manual Merit", q_vec, b_vec


def print_grid_audit(grid: GridModel):
    """Print fleet specs, measured power-system factors, and exact 2-level equations."""
    st = grid.stats
    print("=" * 106)
    print(f"MODE = '{grid.mode.upper()}' | {grid.title}")
    print("=" * 106)
    if grid.mode == "kazarlis":
        print("  Sources: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II-III] + Malaysian ST/TNB O&M proxies")
        print(f"  District X Sub-Sectors : {st['sector_max']} (Sum = {sum(st['sector_max'].values()):.0f} MW)")
        print(f"  Peak Load: {st['peak_mw']:.1f} MW | Avg: {st['avg_mw']:.2f} MW | Installed Cap: {grid.total_dispatchable_mw:.1f} MW ({grid.n_gen} units)")
        print(f"  Diversity (DF): {st['df']:.3f} | Load Factor (LF): {100*st['lf']:.2f}% | Utilization (UF): {100*st['uf']:.2f}%")
    else:
        print("  Real CSV Inputs (Malaysia Only):")
        print("    1. gso_power_stations_taac2024.csv               (https://www.gso.org.my/SystemData/PowerStation.aspx)")
        print("    2. SystemDemand(01-Nov-2026_to_01-Dec-2026).csv  (https://www.gso.org.my/SystemData/SystemDemand.aspx)")
        print("    3. gso_currentgen_1month.csv                     (https://www.gso.org.my/SystemData/CurrentGen.aspx)")
        print(f"  RP4 Tariffs (Single Buyer/ST): Coal ACP=RM {COAL_RM_MMBTU:.2f}/mmBTU | Gas T1=RM {GAS_T1_RM_MMBTU:.2f} | Gas T2=RM {GAS_T2_RM_MMBTU:.2f} | Base={RP4_BASE_GEN_RM_MWH:.2f} RM/MWh")
        print(f"  Fleet      : {grid.n_gen} dispatchable = {grid.total_dispatchable_mw:,.2f} MW (+ {grid.taac_solar_count} Solar = {grid.taac_solar_mw:,.2f} MW)")
        print(f"  31-Day Load: Peak {st['peak_mw']:,.1f} MW ({grid.peak_day}) | Min {st['min_mw']:,.1f} MW | Avg {st['avg_mw']:,.1f} MW")
        print(f"  Factors    : DF = {st['df']:.3f} | Monthly LF = {100*st['lf']:.2f}% (Peak-Day {100*st['lf_peak_day']:.2f}%) | UF = {100*st['uf']:.2f}% | ResMargin = {100*st['reserve_margin']:.2f}%")

    print(f"\n=== {grid.n_gen}-UNIT FLEET & RM COST RATES ===")
    print(f"{'ID':>3s} {'Station':30s} {'Class':9s} {'Pmin':>6s} {'Pmax':>7s} {'a(RM/h)':>8s} {'b(RM/MWh)':>9s} {'VOM':>5s} {'Lab/h':>7s} {'SU(RM)':>9s}")
    print("-" * 106)
    for i, u in enumerate(grid.units):
        print(
            f"G{i+1:02d} {u.short_name[:30]:30s} {u.gen_class:9s} "
            f"{u.p_min:6.1f} {u.p_max:7.1f} {u.a_fuel:8.0f} {u.b_fuel:9.2f} "
            f"{u.vom:5.1f} {u.labour:7.0f} {u.su_rm:9.0f}"
        )

    print("\n=== EXPLICIT 2-LEVEL HEAVISIDE UNIT-STEP EQUATIONS ===")
    print(f"  Encoding ({grid.n_bits}-bit, 2^{grid.n_bits}={2**grid.n_bits:.2e}): direct 4-bit int q_i in 0b0000..0b1111 (0..15), b_i = q_i/15")
    print(f"    D_cut,i = {grid.d_cut_base_mw:,.0f} + {grid.d_cut_span_mw:,.0f}*b_i = {grid.d_cut_base_mw:,.0f} + {grid.d_cut_step_mw:.0f}*q_i [MW]")
    print("  Level 1: u_i(t) = u(D_net(t) - D_cut,i),  G_i(t) = u_i(t)*[P_min,i + alpha(t)*(P_max,i - P_min,i)],  S(b,t) = sum G_i(t)")
    h_str = f" + {grid.pen_hydro_exc:,.0f}*max(0, E_hydro-{grid.hydro_daily_cap_mwh:,.0f})" if grid.hydro_daily_cap_mwh else ""
    print(f"  Level 2: C_RM(b) = sum[Fuel + SU + VOM*G + Lab*u] + {grid.pen_blackout:,.0f}*Unmet + {grid.pen_reserve:,.0f}*ResDef + {grid.pen_waste:,.0f}*Waste + {grid.pen_spill:,.0f}*Spill{h_str}")


def run_scenario_sweep(grid: GridModel):
    """Manual threshold sweeps (no optimizer) -> {prefix}scenarios.csv."""
    n = grid.n_gen
    div = 1e6 if grid.has_real_gso else 1.0
    unit = "M RM" if grid.has_real_gso else "RM"
    fmt = ".2f" if grid.has_real_gso else ",.2f"
    man_lbl, _, man_b = get_manual_baseline(grid)

    if grid.mode == "kazarlis":
        scenarios = [
            ("All always ON (b=0.0)",   (0.0,) * n),
            ("All mid cut-in (b=0.5)",  (0.5,) * n),
            ("All high cut-in (b=0.8)", (0.8,) * n),
            ("Base+Mid+Peak guess 1",   man_b),
            ("Base+Mid+Peak guess 2",   (0.00, 0.00, 0.53, 0.60, 0.67, 0.80, 0.87, 0.87, 0.93, 1.00)),
            ("Cheaper-first ramp",      (0.00, 0.00, 0.53, 0.53, 0.73, 0.80, 0.93, 0.87, 0.93, 1.00)),
            ("Only Base ON (blackout)", (0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)),
        ]
    else:
        scenarios = [
            ("All-ON (q=0, 12.6 GW)",          (0.0,) * n),
            ("All Mid Cut-In (q=7, 16.8 GW)",  (7.0 / 15.0,) * n),
            ("All High Cut-In (q=12, 19.8 GW)",(12.0 / 15.0,) * n),
            ("Coal-Only (Blackout)",           tuple(0.0 if u.fuel == "Coal" else 1.0 for u in grid.units)),
            ("Coal+Hydro Only (Blackout)",     tuple(0.0 if u.fuel in ("Coal", "Water") else 1.0 for u in grid.units)),
            (f"{man_lbl} (dynamic)",           man_b),
        ]

    print(f"\n=== MANUAL SCENARIO SWEEP (NO OPTIMIZER — {unit}/DAY) ===")
    print(f"{'Scenario':32s} | {'Train':>11s} | {'Fuel':>9s} {'Maint':>9s} {'Lab':>8s} {'SU':>8s} | {'UpHrs':>5s} {'Waste':>8s} {'Unmet':>7s} {'ResDef':>7s} | {'PeakTotal':>12s}")
    print("-" * 126)

    rows = []
    for name, b_vec in scenarios:
        dcut = dcut_from_b(b_vec, grid)
        tr = evaluate_b_rm(b_vec, grid)
        pk = simulate_day(dcut, grid, day=grid.peak_day, full=True)
        v_all = evaluate_all_days_rm(dcut, grid)
        print(
            f"{name:32s} | {format(tr/div, fmt):>11s} | {pk['fuel_rm']/div:9.2f} {pk['maint_rm']/div:9.2f} "
            f"{pk['labour_rm']/div:8.2f} {pk['startup_rm']/div:8.2f} | {pk['total_uptime_h']:5d} "
            f"{pk['waste_cap_mwh']:8.0f} {pk['unmet_mwh']:7.0f} {pk['res_def_mwh']:7.0f} | {format(pk['total_rm']/div, fmt):>12s}"
        )
        rows.append({
            "scenario": name, "train_rm_day": round(tr, 2),
            "peak_operating_rm": round(pk["operating_rm"], 2), "peak_total_rm": round(pk["total_rm"], 2),
            "peak_fuel_rm": round(pk["fuel_rm"], 2), "peak_maint_rm": round(pk["maint_rm"], 2),
            "peak_labour_rm": round(pk["labour_rm"], 2), "peak_startup_rm": round(pk["startup_rm"], 2),
            "peak_penalty_rm": round(pk["penalty_rm"], 2), "peak_unmet_mwh": round(pk["unmet_mwh"], 2),
            "peak_res_def_mwh": round(pk["res_def_mwh"], 2), "peak_waste_cap_mwh": round(pk["waste_cap_mwh"], 2),
            "peak_hydro_mwh": round(pk["hydro_mwh"], 2),
            "month31_mean_total_rm": round(v_all["mean_total_rm"], 2),
            "month31_zero_blackout_days": v_all["zero_blackout_days"],
        })

    out_csv = os.path.join(BASE_DIR, f"{grid.prefix}scenarios.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"Saved -> {out_csv}")
    return rows


def run_multi_seed(grid: GridModel, seeds):
    """Run Random, GA, and ACO across `seeds` and write per-seed, convergence, and Best-of-N CSVs."""
    n = grid.n_gen
    div = 1e6 if grid.has_real_gso else 1.0
    unit = "M RM" if grid.has_real_gso else "RM"
    fmt = "10.3f" if grid.has_real_gso else "11,.1f"

    man_lbl, man_q, man_b = get_manual_baseline(grid)
    all_on_q = [0] * n
    manual_q = list(man_q)
    allon_tr  = evaluate_q_rm(all_on_q, grid)
    manual_tr = evaluate_b_rm(man_b, grid)

    workers = min(MAX_WORKERS, 3 * len(seeds))
    print(
        f"\n=== MULTI-SEED BENCHMARK ({grid.mode.upper()} | n={len(seeds)} seeds | "
        f"POP={POP_SIZE} x EPOCHS={EPOCHS} = {EVAL_BUDGET:,} evals | "
        f"GA Kill={100*GA_KILL_FRAC:.0f}% (Keep {GA_KEEP_TOP}) | ACO Elite={ACO_ELITE_TOP} | "
        f"Workers={workers}/{_CPU_COUNT} cores) ==="
    )
    print(f"  Baselines ({unit}/d): All-ON = {format(allon_tr/div, fmt).strip()} | {man_lbl} = {format(manual_tr/div, fmt).strip()}")
    print(f"{'Seed':>4s} | {'Random':>12s} {'Time':>6s} | {'GA':>12s} {'Time':>6s} | {'ACO':>12s} {'Time':>6s} | {'Winner':>6s}")
    print("-" * 80)

    r_costs, g_costs, a_costs = [], [], []
    r_times, g_times, a_times = [], [], []
    r_hists, g_hists, a_hists = [], [], []
    best_r = (float("inf"), None, -1)
    best_g = (float("inf"), None, -1)
    best_a = (float("inf"), None, -1)
    per_seed_rows = []

    jobs = [(algo, s, None) for s in seeds for algo in ("random", "ga", "aco")]
    t_wall = time.perf_counter()

    def _consume(results_iter):
        nonlocal best_r, best_g, best_a
        bucket = {}
        for algo, s, _, out in results_iter:
            bucket[algo] = out
            if len(bucket) == 3:
                rb, rc, rh, rt = bucket["random"]
                gb, gc, gh, gt = bucket["ga"]
                ab, ac, ah, at = bucket["aco"]
                bucket.clear()
                r_costs.append(rc); r_times.append(rt); r_hists.append(rh)
                g_costs.append(gc); g_times.append(gt); g_hists.append(gh)
                a_costs.append(ac); a_times.append(at); a_hists.append(ah)
                if rc < best_r[0]: best_r = (rc, rb[:], s)
                if gc < best_g[0]: best_g = (gc, gb[:], s)
                if ac < best_a[0]: best_a = (ac, ab[:], s)
                win = "GA" if gc < ac else ("ACO" if ac < gc else "TIE")
                print(f"{s:4d} | {format(rc/div, fmt):>12s} {rt:5.2f}s | {format(gc/div, fmt):>12s} {gt:5.2f}s | {format(ac/div, fmt):>12s} {at:5.2f}s | {win:>6s}", flush=True)
                per_seed_rows.append({
                    "seed": s, "random_rm": round(rc, 2), "random_time_s": round(rt, 5),
                    "ga_rm": round(gc, 2), "ga_time_s": round(gt, 5),
                    "aco_rm": round(ac, 2), "aco_time_s": round(at, 5), "winner_ga_vs_aco": win,
                })

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(grid,)
        ) as pool:
            _consume(pool.map(_job_run, jobs))
    else:
        _init_worker(grid)
        _consume(_job_run(j) for j in jobs)

    wall_s = time.perf_counter() - t_wall
    ga_wins  = sum(1 for g, a in zip(g_costs, a_costs) if g < a)
    aco_wins = sum(1 for g, a in zip(g_costs, a_costs) if a < g)
    print(f"\n=== AGGREGATE STATS ({len(seeds)} SEEDS | {unit}/DAY | Wall {wall_s:.2f}s on {workers} cores) ===")
    for lbl, cs, ts in [("Random", r_costs, r_times), (f"GA (p_mut={GA_PMUT[grid.mode]})", g_costs, g_times), (f"ACO (rho={ACO_RHO[grid.mode]})", a_costs, a_times)]:
        b, m, sd, w = _stats(cs)
        print(f"  {lbl:18s} | Best={format(b/div, fmt).strip():>10s}  Mean={format(m/div, fmt).strip():>10s}  Std={format(sd/div, fmt).strip():>8s}  Worst={format(w/div, fmt).strip():>10s} | {float(np.mean(ts)):.3f}s ({100*(m-allon_tr)/allon_tr:+.1f}% vs All-ON)")
    print(f"  Head-to-Head: GA wins = {ga_wins}/{len(seeds)} | ACO wins = {aco_wins}/{len(seeds)}")

    best_methods = [
        ("All-ON",  all_on_q,  dcut_from_q(all_on_q, grid),  -1),
        (man_lbl,   manual_q,  dcut_from_b(man_b, grid),     -1),
        ("Random",  best_r[1], dcut_from_q(best_r[1], grid), best_r[2]),
        ("GA",      best_g[1], dcut_from_q(best_g[1], grid), best_g[2]),
        ("ACO",     best_a[1], dcut_from_q(best_a[1], grid), best_a[2]),
    ]
    pk_map, v_all_map, best_rows = {}, {}, []
    for name, qv, dv, wseed in best_methods:
        tr = sum(simulate_day(dv, grid, day=d) for d in grid.train_days) / float(len(grid.train_days))
        pk = simulate_day(dv, grid, day=grid.peak_day, full=True)
        v_all = evaluate_all_days_rm(dv, grid)
        pk_map[name], v_all_map[name] = pk, v_all
        row = {
            "method": name, "best_seed": wseed, "train_rm_day": round(tr, 2),
            "peak_operating_rm": round(pk["operating_rm"], 2), "peak_total_rm": round(pk["total_rm"], 2),
            "peak_fuel_rm": round(pk["fuel_rm"], 2), "peak_maint_rm": round(pk["maint_rm"], 2),
            "peak_labour_rm": round(pk["labour_rm"], 2), "peak_startup_rm": round(pk["startup_rm"], 2),
            "peak_penalty_rm": round(pk["penalty_rm"], 2), "peak_waste_mwh": round(pk["waste_cap_mwh"], 2),
            "peak_unmet_mwh": round(pk["unmet_mwh"], 2), "peak_res_def_mwh": round(pk["res_def_mwh"], 2),
            "peak_coal_mwh": round(pk["coal_mwh"], 2), "peak_gas_mwh": round(pk["gas_mwh"], 2),
            "peak_hydro_mwh": round(pk["hydro_mwh"], 2), "peak_solar_mwh": round(pk["solar_mwh"], 2),
            "peak_uptime_h": pk["total_uptime_h"],
            "month31_mean_total_rm": round(v_all["mean_total_rm"], 2),
            "month31_mean_op_rm": round(v_all["mean_operating_rm"], 2),
            "month31_zero_blackout_days": v_all["zero_blackout_days"],
            "month31_strict_feas_days": v_all["strict_feasible_days"],
            "bits_str": q_to_bin_str(qv),
        }
        for i in range(n):
            row[f"bin{i+1}"]  = f"{qv[i]:04b}"
            row[f"q{i+1}"]    = qv[i]
            row[f"b{i+1}"]    = round((dv[i] - grid.d_cut_base_mw) / grid.d_cut_span_mw, 4)
            row[f"dcut{i+1}"] = round(dv[i], 1)
            row[f"up{i+1}"]   = pk["uptime_hrs"][i]
        best_rows.append(row)

    pref = grid.prefix
    p_seed = os.path.join(BASE_DIR, f"{pref}per_seed.csv")
    p_conv = os.path.join(BASE_DIR, f"{pref}convergence.csv")
    p_best = os.path.join(BASE_DIR, f"{pref}best_summary.csv")
    p_24h  = os.path.join(BASE_DIR, f"{pref}best_schedule_24h.csv")
    p_31d  = os.path.join(BASE_DIR, f"{pref}best_31days.csv")

    with open(p_seed, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys())); w.writeheader(); w.writerows(per_seed_rows)

    rh_a, gh_a, ah_a = np.array(r_hists, dtype=float), np.array(g_hists, dtype=float), np.array(a_hists, dtype=float)
    dd = 1 if len(seeds) > 1 else 0
    with open(p_conv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "evals", "random_mean_rm", "random_std_rm", "ga_mean_rm", "ga_std_rm", "aco_mean_rm", "aco_std_rm"])
        for ep in range(EPOCHS):
            w.writerow([
                ep+1, (ep+1)*POP_SIZE,
                round(float(np.mean(rh_a[:, ep])), 2), round(float(np.std(rh_a[:, ep], ddof=dd)), 2),
                round(float(np.mean(gh_a[:, ep])), 2), round(float(np.std(gh_a[:, ep], ddof=dd)), 2),
                round(float(np.mean(ah_a[:, ep])), 2), round(float(np.std(ah_a[:, ep], ddof=dd)), 2),
            ])

    with open(p_best, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(best_rows[0].keys())); w.writeheader(); w.writerows(best_rows)

    p_pk = grid.profiles[grid.peak_day]
    h_fields = [
        "hour", "demand_mw", "solar_mw", "net_demand_mw", "req_cap_110_mw",
        "gso_coal_mw", "gso_gas_mw", "gso_hydro_mw",
        "allon_cap_mw", "manual_cap_mw",
        "ga_cap_mw", "ga_supply_mw", "ga_coal_mw", "ga_gas_mw", "ga_hydro_mw",
        "aco_cap_mw", "aco_supply_mw", "aco_coal_mw", "aco_gas_mw", "aco_hydro_mw",
    ] + [f"ga_g{i+1}" for i in range(n)] + [f"aco_g{i+1}" for i in range(n)]
    with open(p_24h, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=h_fields); w.writeheader()
        for t in range(HOURS):
            row = {
                "hour": t, "demand_mw": round(p_pk.demand[t], 2),
                "solar_mw": round(p_pk.solar[t], 2), "net_demand_mw": round(p_pk.net[t], 2),
                "req_cap_110_mw": round((1.0 + RESERVE_FRAC) * p_pk.net[t], 2),
                "gso_coal_mw": round(p_pk.coal_act[t], 2), "gso_gas_mw": round(p_pk.gas_act[t], 2),
                "gso_hydro_mw": round(p_pk.hydro_act[t], 2),
                "allon_cap_mw": round(pk_map["All-ON"]["cap_on"][t], 2),
                "manual_cap_mw": round(pk_map[man_lbl]["cap_on"][t], 2),
                "ga_cap_mw": round(pk_map["GA"]["cap_on"][t], 2), "ga_supply_mw": round(pk_map["GA"]["s_tot"][t], 2),
                "ga_coal_mw": round(pk_map["GA"]["coal_hr"][t], 2), "ga_gas_mw": round(pk_map["GA"]["gas_hr"][t], 2),
                "ga_hydro_mw": round(pk_map["GA"]["hydro_hr"][t], 2),
                "aco_cap_mw": round(pk_map["ACO"]["cap_on"][t], 2), "aco_supply_mw": round(pk_map["ACO"]["s_tot"][t], 2),
                "aco_coal_mw": round(pk_map["ACO"]["coal_hr"][t], 2), "aco_gas_mw": round(pk_map["ACO"]["gas_hr"][t], 2),
                "aco_hydro_mw": round(pk_map["ACO"]["hydro_hr"][t], 2),
            }
            for i in range(n):
                row[f"ga_g{i+1}"] = round(pk_map["GA"]["g_mat"][t][i], 2)
                row[f"aco_g{i+1}"] = round(pk_map["ACO"]["g_mat"][t][i], 2)
            w.writerow(row)

    print(f"Saved -> {p_seed}\nSaved -> {p_conv}\nSaved -> {p_best}\nSaved -> {p_24h}")

    if grid.has_real_gso:
        with open(p_31d, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "day", "is_train_day", "peak_demand_mw", "peak_net_mw",
                "gso_est_op_rm", "allon_total_rm", "manual_total_rm",
                "ga_total_rm", "ga_op_rm", "ga_unmet_mwh",
                "aco_total_rm", "aco_op_rm", "aco_unmet_mwh",
            ])
            for idx, day in enumerate(grid.all_days):
                p = grid.profiles[day]
                gd = actual_gso_operating_rm(grid, day)
                ao = v_all_map["All-ON"]["per_day"][idx]
                mn = v_all_map[man_lbl]["per_day"][idx]
                ga = v_all_map["GA"]["per_day"][idx]
                ac = v_all_map["ACO"]["per_day"][idx]
                w.writerow([
                    day, 1 if day in grid.train_days else 0, round(max(p.demand), 1), round(max(p.net), 1),
                    round(gd["operating_rm"], 2), round(ao["total_rm"], 2), round(mn["total_rm"], 2),
                    round(ga["total_rm"], 2), round(ga["operating_rm"], 2), round(ga["unmet_mwh"], 2),
                    round(ac["total_rm"], 2), round(ac["operating_rm"], 2), round(ac["unmet_mwh"], 2),
                ])
        print(f"Saved -> {p_31d}")

    return {"ga_costs": g_costs, "ga_times": g_times, "aco_costs": a_costs, "aco_times": a_times}


def run_param_sweeps(grid: GridModel, seeds, default_cache=None):
    """Parameter Sensitivity Study: GA p_mut & ACO rho (1 parallel batch across all cores) -> CSV."""
    nb = grid.n_bits
    div = 1e6 if grid.has_real_gso else 1.0
    fmt = "10.3f" if grid.has_real_gso else "11,.1f"
    pm_default  = GA_PMUT[grid.mode]
    rho_default = ACO_RHO[grid.mode]

    # Collect all non-cached GA & ACO sweep tasks into ONE unified parallel batch
    sweep_jobs = []
    for pm in GA_PMUT_SWEEP[grid.mode]:
        if not (default_cache is not None and abs(pm - pm_default) < 1e-12):
            sweep_jobs.extend(("ga", s, pm) for s in seeds)
    for rh in ACO_RHO_SWEEP:
        if not (default_cache is not None and abs(rh - rho_default) < 1e-12):
            sweep_jobs.extend(("aco", s, rh) for s in seeds)

    ga_map  = collections.defaultdict(lambda: ([], []))
    aco_map = collections.defaultdict(lambda: ([], []))
    workers = min(MAX_WORKERS, max(1, len(sweep_jobs)))
    t_wall = time.perf_counter()
    print(f"\n=== PARAMETER SENSITIVITY SWEEPS ({len(sweep_jobs)} runs across {workers}/{_CPU_COUNT} CPU cores) ===", flush=True)

    total_jobs = len(sweep_jobs)
    if total_jobs:
        done = 0

        def _record(res):
            nonlocal done
            algo, _, param, (_, cost, _, elapsed) = res
            target = ga_map[param] if algo == "ga" else aco_map[param]
            target[0].append(cost); target[1].append(elapsed)
            done += 1
            dt = time.perf_counter() - t_wall
            eta = (dt / done) * (total_jobs - done)
            print(
                f"\r  Progress: [{done:3d}/{total_jobs}] ({100.0*done/total_jobs:5.1f}%) | "
                f"Elapsed {dt:5.1f}s | ETA {eta:5.1f}s | Last: {algo.upper()}={param}   ",
                end="", flush=True,
            )

        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, initializer=_init_worker, initargs=(grid,)
            ) as pool:
                futs = [pool.submit(_job_run, j) for j in sweep_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    _record(fut.result())
        else:
            _init_worker(grid)
            for j in sweep_jobs:
                _record(_job_run(j))
        print()

    print(f"--- PARAMETER STUDY A: GA p_mut ({len(seeds)} seeds each | batch wall {time.perf_counter()-t_wall:.2f}s) ---")
    ga_rows = []
    for pm in GA_PMUT_SWEEP[grid.mode]:
        if default_cache is not None and abs(pm - pm_default) < 1e-12:
            cs, ts = default_cache["ga_costs"], default_cache["ga_times"]
        else:
            cs, ts = ga_map[pm]
        b, m, sd, w = _stats(cs)
        mt = float(np.mean(ts))
        print(f"  p_mut={pm:6.3f} (~{pm*nb:4.1f} flips) | Best={format(b/div, fmt).strip()}  Mean={format(m/div, fmt).strip()}  Std={format(sd/div, fmt).strip()} | {mt:.3f}s", flush=True)
        ga_rows.append({"p_mut": pm, "expected_flips": round(pm*nb, 2), "best_rm": round(b, 2),
                        "mean_rm": round(m, 2), "std_rm": round(sd, 2), "worst_rm": round(w, 2), "mean_time_s": round(mt, 5)})

    print(f"\n--- PARAMETER STUDY B: ACO rho ({len(seeds)} seeds each) ---")
    aco_rows = []
    for rh in ACO_RHO_SWEEP:
        if default_cache is not None and abs(rh - rho_default) < 1e-12:
            cs, ts = default_cache["aco_costs"], default_cache["aco_times"]
        else:
            cs, ts = aco_map[rh]
        b, m, sd, w = _stats(cs)
        mt = float(np.mean(ts))
        print(f"  rho={rh:5.2f} | Best={format(b/div, fmt).strip()}  Mean={format(m/div, fmt).strip()}  Std={format(sd/div, fmt).strip()} | {mt:.3f}s", flush=True)
        aco_rows.append({"rho": rh, "best_rm": round(b, 2), "mean_rm": round(m, 2),
                         "std_rm": round(sd, 2), "worst_rm": round(w, 2), "mean_time_s": round(mt, 5)})

    p_ga  = os.path.join(BASE_DIR, f"{grid.prefix}param_ga.csv")
    p_aco = os.path.join(BASE_DIR, f"{grid.prefix}param_aco.csv")
    with open(p_ga, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ga_rows[0].keys())); w.writeheader(); w.writerows(ga_rows)
    with open(p_aco, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aco_rows[0].keys())); w.writeheader(); w.writerows(aco_rows)
    print(f"Saved -> {p_ga}\nSaved -> {p_aco}")
    return ga_rows, aco_rows
