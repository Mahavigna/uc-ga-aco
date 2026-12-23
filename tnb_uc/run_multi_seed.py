"""
run_multi_seed.py — Stage 3: Unified 20-Seed Rubric Benchmark & Parameter Sweeps (2 Modes)
Usage:
  python3 tnb_uc/run_multi_seed.py --mode kazarlis   -> kazarlis_stage3_*.csv
  python3 tnb_uc/run_multi_seed.py --mode gso        -> gso_stage3_*.csv
Flat procedural Python (zero custom classes). Reuses run_single_seed.py operators identically.
"""

import csv
import os
import time
import numpy as np

from uc_model import (
    BASE_DIR,
    actual_gso_operating_rm,
    b_to_dcut,
    bits_to_str,
    decode_b,
    decode_q,
    evaluate_all_days_rm,
    evaluate_training_rm,
    load_case,
    parse_mode,
    q_to_bits,
    total_cost_rm,
)
from run_single_seed import run_aco, run_ga, run_random_search

SEEDS = list(range(20))


def stats_summary(vals):
    arr = np.array(vals, dtype=float)
    return float(np.min(arr)), float(np.mean(arr)), float(np.std(arr, ddof=1)), float(np.max(arr))


def main():
    mode = parse_mode()
    C = load_case(mode)
    t_start = time.perf_counter()

    n, nb, pop, eps = C["n_gen"], C["n_bits"], C["pop_size"], C["epochs"]
    div = C["cost_unit_div"]
    unit = "M RM" if div > 1 else "RM"
    fmt = "10.3f" if div > 1 else "11,.1f"

    print("=" * 106)
    print(f"STAGE 3 ({mode.upper()}): 20-SEED RUBRIC BENCHMARK — {C['title']}")
    print(f"  Budget : POP={pop} x EPOCHS={eps} = {pop*eps:,} evals | Seeds: 0..19 (n=20)")
    print(f"  Default: GA (p_c={C['p_cross']}, p_mut={C['p_mut']}) vs ACO (rho={C['rho']}, Q={C['q_deposit']:.0e})")
    print("=" * 106)

    all_on_bits = [0] * nb
    manual_bits = q_to_bits(C["manual_q"])
    allon_tr  = evaluate_training_rm(tuple(0.0 for _ in range(n)), C)
    manual_tr = evaluate_training_rm(C["manual_b"], C)
    print(f"  Fixed Baselines ({unit}/day): All-ON = {format(allon_tr/div, fmt).strip()} | {C['manual_label']} = {format(manual_tr/div, fmt).strip()}\n")

    rand_costs, ga_costs, aco_costs = [], [], []
    rand_times, ga_times, aco_times = [], [], []
    rand_hists, ga_hists, aco_hists = [], [], []
    best_rand = (float("inf"), None, -1)
    best_ga   = (float("inf"), None, -1)
    best_aco  = (float("inf"), None, -1)

    per_seed_rows = []
    print(f"{'Seed':>4s} | {'Random':>12s} {'Time':>6s} | {'GA':>12s} {'Time':>6s} | {'ACO':>12s} {'Time':>6s} | {'Winner':>6s}")
    print("-" * 80)
    for s in SEEDS:
        rb, rc, rh, _, rt = run_random_search(s, C)
        gb, gc, gh, _, gt = run_ga(s, C, p_mut=C["p_mut"])
        ab, ac, ah, _, at = run_aco(s, C, rho=C["rho"])

        rand_costs.append(rc); rand_times.append(rt); rand_hists.append(rh)
        ga_costs.append(gc);   ga_times.append(gt);   ga_hists.append(gh)
        aco_costs.append(ac);  aco_times.append(at);  aco_hists.append(ah)
        if rc < best_rand[0]: best_rand = (rc, rb[:], s)
        if gc < best_ga[0]:   best_ga   = (gc, gb[:], s)
        if ac < best_aco[0]:  best_aco  = (ac, ab[:], s)

        win = "GA" if gc < ac else ("ACO" if ac < gc else "TIE")
        print(f"{s:4d} | {format(rc/div, fmt):>12s} {rt:5.2f}s | {format(gc/div, fmt):>12s} {gt:5.2f}s | {format(ac/div, fmt):>12s} {at:5.2f}s | {win:>6s}", flush=True)
        per_seed_rows.append({
            "seed": s,
            "random_rm": round(rc, 2), "random_time_s": round(rt, 5),
            "ga_rm": round(gc, 2),     "ga_time_s": round(gt, 5),
            "aco_rm": round(ac, 2),    "aco_time_s": round(at, 5),
            "winner_ga_vs_aco": win,
        })

    ga_wins  = sum(1 for g, a in zip(ga_costs, aco_costs) if g < a)
    aco_wins = sum(1 for g, a in zip(ga_costs, aco_costs) if a < g)

    print(f"\n=== 20-SEED AGGREGATE STATISTICS ({unit}/DAY) ===")
    print(f"{'Method':18s} | {'Best':>11s} {'Mean':>11s} {'Std':>10s} {'Worst':>11s} | {'Mean Time':>9s} {'vs All-ON':>9s}")
    print("-" * 92)
    for lbl, cs, ts in [
        ("Random", rand_costs, rand_times),
        (f"GA (p_mut={C['p_mut']})", ga_costs, ga_times),
        (f"ACO (rho={C['rho']})", aco_costs, aco_times),
    ]:
        b, m, sd, w = stats_summary(cs)
        print(f"{lbl:18s} | {format(b/div, fmt):>11s} {format(m/div, fmt):>11s} {format(sd/div, fmt):>10s} {format(w/div, fmt):>11s} | {float(np.mean(ts)):7.3f} s {100*(m-allon_tr)/allon_tr:+8.1f}%")
    print(f"  Head-to-Head (20 seeds): GA wins = {ga_wins}/20 | ACO wins = {aco_wins}/20")

    # Parameter Study A: GA p_mut
    print(f"\n=== PARAMETER STUDY A: GA p_mut (20 SEEDS EACH, {pop*eps:,} EVALS) ===")
    ga_param_rows = []
    for pm in C["ga_pmut_sweep"]:
        if abs(pm - C["p_mut"]) < 1e-12:
            cs, ts = ga_costs, ga_times
        else:
            cs, ts = [], []
            for s in SEEDS:
                _, gc, _, _, gt = run_ga(s, C, p_mut=pm)
                cs.append(gc); ts.append(gt)
        b, m, sd, w = stats_summary(cs)
        mt = float(np.mean(ts))
        print(f"  p_mut={pm:6.3f} ({pm*nb:5.2f} flips) | Best={format(b/div, fmt).strip()} Mean={format(m/div, fmt).strip()} Std={format(sd/div, fmt).strip()} | {mt:.3f}s", flush=True)
        ga_param_rows.append({
            "p_mut": pm, "expected_flips": round(pm * nb, 2),
            "best_rm": round(b, 2), "mean_rm": round(m, 2),
            "std_rm": round(sd, 2), "worst_rm": round(w, 2), "mean_time_s": round(mt, 5),
        })

    # Parameter Study B: ACO rho
    print(f"\n=== PARAMETER STUDY B: ACO rho (20 SEEDS EACH, {pop*eps:,} EVALS) ===")
    aco_param_rows = []
    for rh in C["aco_rho_sweep"]:
        if abs(rh - C["rho"]) < 1e-12:
            cs, ts = aco_costs, aco_times
        else:
            cs, ts = [], []
            for s in SEEDS:
                _, ac, _, _, at = run_aco(s, C, rho=rh)
                cs.append(ac); ts.append(at)
        b, m, sd, w = stats_summary(cs)
        mt = float(np.mean(ts))
        print(f"  rho={rh:5.2f} | Best={format(b/div, fmt).strip()} Mean={format(m/div, fmt).strip()} Std={format(sd/div, fmt).strip()} | {mt:.3f}s", flush=True)
        aco_param_rows.append({
            "rho": rh, "best_rm": round(b, 2), "mean_rm": round(m, 2),
            "std_rm": round(sd, 2), "worst_rm": round(w, 2), "mean_time_s": round(mt, 5),
        })

    # Best-of-20 summary
    best_methods = [
        ("All-ON",          all_on_bits, tuple(0.0 for _ in range(n)), -1),
        (C["manual_label"], manual_bits, C["manual_b"],                -1),
        ("Random",          best_rand[1], decode_b(best_rand[1], C),   best_rand[2]),
        ("GA",              best_ga[1],   decode_b(best_ga[1], C),     best_ga[2]),
        ("ACO",             best_aco[1],  decode_b(best_aco[1], C),    best_aco[2]),
    ]
    b20_rows, v_all_best = [], {}
    for name, bits, b_vec, wseed in best_methods:
        qv, dv = decode_q(bits, C), b_to_dcut(b_vec, C)
        tr = evaluate_training_rm(b_vec, C)
        pk = total_cost_rm(b_vec, C, day=C["peak_day"], full=True)
        v_all = evaluate_all_days_rm(b_vec, C)
        v_all_best[name] = v_all
        row = {
            "method": name, "best_seed": wseed, "train_rm_day": round(tr, 2),
            "peak_operating_rm": round(pk["operating_rm"], 2), "peak_total_rm": round(pk["total_rm"], 2),
            "peak_fuel_rm": round(pk["fuel_rm"], 2), "peak_maint_rm": round(pk["maint_rm"], 2),
            "peak_labour_rm": round(pk["labour_rm"], 2), "peak_startup_rm": round(pk["startup_rm"], 2),
            "peak_penalty_rm": round(pk["penalty_rm"], 2), "peak_waste_mwh": round(pk["waste_cap_mwh"], 2),
            "peak_coal_mwh": round(pk["coal_mwh"], 2), "peak_gas_mwh": round(pk["gas_mwh"], 2),
            "peak_hydro_mwh": round(pk["hydro_mwh"], 2), "peak_uptime_h": pk["total_uptime_h"],
            "month31_mean_total_rm": round(v_all["mean_total_rm"], 2),
            "month31_mean_op_rm": round(v_all["mean_operating_rm"], 2),
            "month31_zero_blackout_days": v_all["zero_blackout_days"],
            "month31_strict_feas_days": v_all["strict_feasible_days"],
            "bits_str": bits_to_str(bits, C),
        }
        for i in range(n):
            row[f"bin{i+1}"] = "".join(str(x) for x in bits[4*i:4*i+4])
            row[f"q{i+1}"] = qv[i]; row[f"b{i+1}"] = round(b_vec[i], 4)
            row[f"dcut{i+1}"] = round(dv[i], 1); row[f"up{i+1}"] = pk["uptime_hrs"][i]
        b20_rows.append(row)

    # Write Stage 3 CSVs with mode prefix
    pref = C["prefix"]
    paths = {
        "per_seed": os.path.join(BASE_DIR, f"{pref}stage3_per_seed.csv"),
        "conv":     os.path.join(BASE_DIR, f"{pref}stage3_convergence.csv"),
        "p_ga":     os.path.join(BASE_DIR, f"{pref}stage3_param_ga.csv"),
        "p_aco":    os.path.join(BASE_DIR, f"{pref}stage3_param_aco.csv"),
        "best20":   os.path.join(BASE_DIR, f"{pref}stage3_best20_summary.csv"),
        "best31":   os.path.join(BASE_DIR, f"{pref}stage3_best20_31days.csv"),
    }
    with open(paths["per_seed"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys())); w.writeheader(); w.writerows(per_seed_rows)

    rh_arr, gh_arr, ah_arr = np.array(rand_hists), np.array(ga_hists), np.array(aco_hists)
    with open(paths["conv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "evals", "random_mean_rm", "random_std_rm", "ga_mean_rm", "ga_std_rm", "aco_mean_rm", "aco_std_rm"])
        for ep in range(eps):
            w.writerow([
                ep+1, (ep+1)*pop,
                round(float(np.mean(rh_arr[:, ep])), 2), round(float(np.std(rh_arr[:, ep], ddof=1)), 2),
                round(float(np.mean(gh_arr[:, ep])), 2), round(float(np.std(gh_arr[:, ep], ddof=1)), 2),
                round(float(np.mean(ah_arr[:, ep])), 2), round(float(np.std(ah_arr[:, ep], ddof=1)), 2),
            ])

    with open(paths["p_ga"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ga_param_rows[0].keys())); w.writeheader(); w.writerows(ga_param_rows)
    with open(paths["p_aco"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aco_param_rows[0].keys())); w.writeheader(); w.writerows(aco_param_rows)
    with open(paths["best20"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b20_rows[0].keys())); w.writeheader(); w.writerows(b20_rows)

    if C["has_real_gso"]:
        with open(paths["best31"], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "day", "is_train_day", "peak_demand_mw", "peak_net_mw",
                "gso_est_op_rm", "allon_total_rm", "manual_total_rm",
                "ga_best20_total_rm", "ga_best20_op_rm", "ga_best20_unmet_mwh",
                "aco_best20_total_rm", "aco_best20_op_rm", "aco_best20_unmet_mwh",
            ])
            for idx, day in enumerate(C["all_days"]):
                p = C["day_profiles"][day]
                gd = actual_gso_operating_rm(C, day)
                ao = v_all_best["All-ON"]["per_day"][idx]
                mn = v_all_best[C["manual_label"]]["per_day"][idx]
                ga = v_all_best["GA"]["per_day"][idx]
                ac = v_all_best["ACO"]["per_day"][idx]
                w.writerow([
                    day, 1 if day in C["train_days"] else 0, round(max(p["demand"]),1), round(max(p["net"]),1),
                    round(gd["operating_rm"],2), round(ao["total_rm"],2), round(mn["total_rm"],2),
                    round(ga["total_rm"],2), round(ga["operating_rm"],2), round(ga["unmet_mwh"],2),
                    round(ac["total_rm"],2), round(ac["operating_rm"],2), round(ac["unmet_mwh"],2),
                ])

    print(f"\nStage 3 ({mode.upper()}) complete in {time.perf_counter()-t_start:.2f} s.")
    for k, p in paths.items():
        if k == "best31" and not C["has_real_gso"]:
            continue
        print(f"Saved -> {p}")


if __name__ == "__main__":
    main()
