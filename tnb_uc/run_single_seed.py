"""
run_single_seed.py — Stage 2: Unified Single-Seed (seed=0) Transparent GA vs. ACO Run (2 Modes)
Usage:
  python3 tnb_uc/run_single_seed.py --mode kazarlis   -> kazarlis_single_seed*.csv
  python3 tnb_uc/run_single_seed.py --mode gso        -> gso_single_seed*.csv
Flat procedural Python (zero custom classes). Shared GA/ACO operators used identically in both modes.
"""

import csv
import os
import random
import time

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
from sweep_scenarios import print_grid_and_equations

SEED = 0


def eval_bits(bits, C):
    return evaluate_training_rm(decode_b(bits, C), C)


def run_random_search(seed, C):
    rng = random.Random(seed)
    n_bits, pop_size, epochs = C["n_bits"], C["pop_size"], C["epochs"]
    t0 = time.perf_counter()
    best_cost, best_bits = float("inf"), None
    hist_best, hist_mean = [], []
    for _ in range(epochs):
        ep_sum = 0.0
        for _ in range(pop_size):
            bits = [rng.randint(0, 1) for _ in range(n_bits)]
            c = eval_bits(bits, C)
            ep_sum += c
            if c < best_cost:
                best_cost, best_bits = c, bits[:]
        hist_best.append(best_cost)
        hist_mean.append(ep_sum / float(pop_size))
    return best_bits, best_cost, hist_best, hist_mean, time.perf_counter() - t0


def run_ga(seed, C, p_mut=None):
    """Truncation GA: keep top 10%, kill bottom 90%, refill via single-point crossover + bit-flip mutation."""
    rng = random.Random(seed)
    n_bits, pop_size, epochs = C["n_bits"], C["pop_size"], C["epochs"]
    keep_top, p_cross = C["keep_top"], C["p_cross"]
    pm = C["p_mut"] if p_mut is None else p_mut
    t0 = time.perf_counter()

    pop = [[rng.randint(0, 1) for _ in range(n_bits)] for _ in range(pop_size)]
    best_cost, best_bits = float("inf"), None
    hist_best, hist_mean = [], []

    for _ in range(epochs):
        scored = []
        ep_sum = 0.0
        for chrom in pop:
            c = eval_bits(chrom, C)
            ep_sum += c
            scored.append((c, chrom))
        scored.sort(key=lambda x: x[0])

        if scored[0][0] < best_cost:
            best_cost, best_bits = scored[0][0], scored[0][1][:]
        hist_best.append(best_cost)
        hist_mean.append(ep_sum / float(pop_size))

        survivors = [chrom for _, chrom in scored[:keep_top]]
        next_pop = [chrom[:] for chrom in survivors]
        while len(next_pop) < pop_size:
            p1, p2 = rng.choice(survivors), rng.choice(survivors)
            if rng.random() < p_cross:
                cut = rng.randint(1, n_bits - 1)
                child = p1[:cut] + p2[cut:]
            else:
                child = p1[:]
            for j in range(n_bits):
                if rng.random() < pm:
                    child[j] ^= 1
            next_pop.append(child)
        pop = next_pop

    return best_bits, best_cost, hist_best, hist_mean, time.perf_counter() - t0


def run_aco(seed, C, rho=None):
    """Bit-Slot ACO: n_bits pairs (w0,w1); sample pop_size ants; evaporate; deposit Q/(C+1) on top 10%."""
    rng = random.Random(seed)
    n_bits, pop_size, epochs = C["n_bits"], C["pop_size"], C["epochs"]
    keep_top, q_dep, tau_min = C["keep_top"], C["q_deposit"], C["tau_min"]
    evap = 1.0 - (C["rho"] if rho is None else rho)
    t0 = time.perf_counter()

    w0, w1 = [1.0] * n_bits, [1.0] * n_bits
    best_cost, best_bits = float("inf"), None
    hist_best, hist_mean = [], []

    for _ in range(epochs):
        ants = []
        ep_sum = 0.0
        for _ in range(pop_size):
            bits = [1 if rng.random() < (w1[j] / (w0[j] + w1[j])) else 0 for j in range(n_bits)]
            c = eval_bits(bits, C)
            ep_sum += c
            ants.append((c, bits))
        ants.sort(key=lambda x: x[0])

        if ants[0][0] < best_cost:
            best_cost, best_bits = ants[0][0], ants[0][1][:]
        hist_best.append(best_cost)
        hist_mean.append(ep_sum / float(pop_size))

        for j in range(n_bits):
            w0[j] = max(tau_min, evap * w0[j])
            w1[j] = max(tau_min, evap * w1[j])

        for c, bits in ants[:keep_top]:
            dep = q_dep / (c + 1.0)
            for j in range(n_bits):
                if bits[j]:
                    w1[j] += dep
                else:
                    w0[j] += dep

    return best_bits, best_cost, hist_best, hist_mean, time.perf_counter() - t0


def main():
    mode = parse_mode()
    C = load_case(mode)
    print_grid_and_equations(C)

    n, nb, pop, eps = C["n_gen"], C["n_bits"], C["pop_size"], C["epochs"]
    div = C["cost_unit_div"]
    unit = "M RM/d" if div > 1 else "RM/d"

    print("\n" + "=" * 106)
    print(f"STAGE 2 ({mode.upper()}): SINGLE-SEED BENCHMARK (seed={SEED}, {nb}-bit, POP={pop} x EPOCHS={eps} = {pop*eps:,} evals)")
    print(f"  GA : Keep top {C['keep_top']}%, Kill bottom {100-C['keep_top']}%, p_c={C['p_cross']}, p_mut={C['p_mut']}")
    print(f"  ACO: {nb} bit pairs, rho={C['rho']}, Q={C['q_deposit']:.0e}, deposit on top {C['keep_top']}%")
    print("=" * 106)

    rand_bits, _, rand_hb, rand_hm, t_rand = run_random_search(SEED, C)
    ga_bits,   _, ga_hb,   ga_hm,   t_ga   = run_ga(SEED, C)
    aco_bits,  _, aco_hb,  aco_hm,  t_aco  = run_aco(SEED, C)

    all_on_bits = [0] * nb
    manual_bits = q_to_bits(C["manual_q"])

    print(f"\n=== ALL {eps} EPOCHS TRAINING LOG ({unit}) ===")
    print(f"{'Ep':>3s} {'Evals':>5s} | {'Rand Best':>12s} {'Rand Mean':>12s} | {'GA Best':>12s} {'GA Mean':>12s} | {'ACO Best':>12s} {'ACO Mean':>12s}")
    print("-" * 92)
    fmt = "12.3f" if div > 1 else "12,.0f"
    for ep in range(eps):
        ev = (ep + 1) * pop
        print(
            f"{ep+1:3d} {ev:5d} | {format(rand_hb[ep]/div, fmt)} {format(rand_hm[ep]/div, fmt)} | "
            f"{format(ga_hb[ep]/div, fmt)} {format(ga_hm[ep]/div, fmt)} | "
            f"{format(aco_hb[ep]/div, fmt)} {format(aco_hm[ep]/div, fmt)}"
        )

    methods = [
        ("All-ON",            all_on_bits, tuple(0.0 for _ in range(n)), 0.0),
        (C["manual_label"],   manual_bits, C["manual_b"],                0.0),
        ("Random",            rand_bits,   decode_b(rand_bits, C),       t_rand),
        ("GA",                ga_bits,     decode_b(ga_bits, C),         t_ga),
        ("ACO",               aco_bits,    decode_b(aco_bits, C),        t_aco),
    ]

    tr_map, pk_map, v_all_map = {}, {}, {}
    print(f"\n=== FINAL SINGLE-SEED COMPARISON ({C['peak_day']} | {unit}) ===")
    print(f"{'Method':15s} | {'Train':>11s} | {'Fuel':>9s} {'Maint':>9s} {'Lab':>7s} {'SU':>7s} {'Pen':>8s} | {'PeakTot':>11s} {'Waste':>7s} {'Def':>6s} | {'Time(s)':>7s}")
    print("-" * 116)
    for name, bits, b_vec, rt in methods:
        tr = evaluate_training_rm(b_vec, C)
        pk = total_cost_rm(b_vec, C, day=C["peak_day"], full=True)
        v_all = evaluate_all_days_rm(b_vec, C)
        tr_map[name], pk_map[name], v_all_map[name] = tr, pk, v_all
        f2 = "11.2f" if div > 1 else "11,.0f"
        print(
            f"{name:15s} | {format(tr/div, f2)} | {pk['fuel_rm']/div:9.2f} {pk['maint_rm']/div:9.2f} "
            f"{pk['labour_rm']/div:7.2f} {pk['startup_rm']/div:7.2f} {pk['penalty_rm']/div:8.2f} | "
            f"{format(pk['total_rm']/div, f2)} {pk['waste_cap_mwh']:7.0f} {pk['unmet_mwh']+pk['res_def_mwh']:6.0f} | {rt:7.3f}"
        )

    q_ga,  dc_ga  = decode_q(ga_bits, C),  b_to_dcut(decode_b(ga_bits, C), C)
    q_aco, dc_aco = decode_q(aco_bits, C), b_to_dcut(decode_b(aco_bits, C), C)
    print(f"\n=== {n}-UNIT BINARY CHROMOSOME -> DECIMAL q_i -> CUT-IN DEMAND D_cut,i (MW) ===")
    print(f"{'ID':>3s} {'Station':28s} {'Class':9s} {'Pmax':>6s} | {'GA Bin':>6s} {'q':>2s} {'Cut(MW)':>7s} {'Up':>3s} | {'ACO Bin':>7s} {'q':>2s} {'Cut(MW)':>7s} {'Up':>3s}")
    print("-" * 102)
    for i in range(n):
        gb = "".join(str(x) for x in ga_bits[4*i:4*i+4])
        ab = "".join(str(x) for x in aco_bits[4*i:4*i+4])
        print(
            f"G{i+1:02d} {C['gen_short'][i][:28]:28s} {C['gen_class'][i]:9s} {C['p_max'][i]:6.0f} | "
            f"{gb:>6s} {q_ga[i]:2d} {dc_ga[i]:7.0f} {pk_map['GA']['uptime_hrs'][i]:2d}h | "
            f"{ab:>7s} {q_aco[i]:2d} {dc_aco[i]:7.0f} {pk_map['ACO']['uptime_hrs'][i]:2d}h"
        )

    # Save CSVs using mode prefix
    pref = C["prefix"]
    csv_hist = os.path.join(BASE_DIR, f"{pref}single_seed.csv")
    csv_sum  = os.path.join(BASE_DIR, f"{pref}single_seed_summary.csv")
    csv_24h  = os.path.join(BASE_DIR, f"{pref}single_seed_schedule_24h.csv")
    csv_31d  = os.path.join(BASE_DIR, f"{pref}single_seed_31days.csv")

    with open(csv_hist, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "evals", "random_best_rm", "random_mean_rm", "ga_best_rm", "ga_mean_rm", "aco_best_rm", "aco_mean_rm"])
        for ep in range(eps):
            w.writerow([ep+1, (ep+1)*pop, round(rand_hb[ep],2), round(rand_hm[ep],2), round(ga_hb[ep],2), round(ga_hm[ep],2), round(aco_hb[ep],2), round(aco_hm[ep],2)])

    sum_fields = [
        "method", "train_rm_day", "peak_operating_rm", "peak_fuel_rm", "peak_maint_rm",
        "peak_labour_rm", "peak_startup_rm", "peak_penalty_rm", "peak_total_rm",
        "peak_waste_mwh", "peak_unmet_mwh", "peak_res_def_mwh", "peak_coal_mwh",
        "peak_gas_mwh", "peak_hydro_mwh", "peak_solar_mwh", "peak_uptime_h",
        "month31_mean_total_rm", "month31_mean_op_rm", "month31_zero_blackout_days",
        "month31_strict_feas_days", "runtime_s", "bits_str",
    ]
    for pfx in ("bin", "q", "b", "dcut", "up"):
        sum_fields.extend([f"{pfx}{i+1}" for i in range(n)])

    with open(csv_sum, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        for name, bits, b_vec, rt in methods:
            qv, dv = decode_q(bits, C), b_to_dcut(b_vec, C)
            pk, v_all = pk_map[name], v_all_map[name]
            row = {
                "method": name, "train_rm_day": round(tr_map[name], 2),
                "peak_operating_rm": round(pk["operating_rm"], 2), "peak_fuel_rm": round(pk["fuel_rm"], 2),
                "peak_maint_rm": round(pk["maint_rm"], 2), "peak_labour_rm": round(pk["labour_rm"], 2),
                "peak_startup_rm": round(pk["startup_rm"], 2), "peak_penalty_rm": round(pk["penalty_rm"], 2),
                "peak_total_rm": round(pk["total_rm"], 2), "peak_waste_mwh": round(pk["waste_cap_mwh"], 2),
                "peak_unmet_mwh": round(pk["unmet_mwh"], 2), "peak_res_def_mwh": round(pk["res_def_mwh"], 2),
                "peak_coal_mwh": round(pk["coal_mwh"], 2), "peak_gas_mwh": round(pk["gas_mwh"], 2),
                "peak_hydro_mwh": round(pk["hydro_mwh"], 2), "peak_solar_mwh": round(pk["solar_mwh"], 2),
                "peak_uptime_h": pk["total_uptime_h"],
                "month31_mean_total_rm": round(v_all["mean_total_rm"], 2),
                "month31_mean_op_rm": round(v_all["mean_operating_rm"], 2),
                "month31_zero_blackout_days": v_all["zero_blackout_days"],
                "month31_strict_feas_days": v_all["strict_feasible_days"],
                "runtime_s": round(rt, 5), "bits_str": bits_to_str(bits, C),
            }
            for i in range(n):
                row[f"bin{i+1}"] = "".join(str(x) for x in bits[4*i:4*i+4])
                row[f"q{i+1}"] = qv[i]; row[f"b{i+1}"] = round(b_vec[i], 4)
                row[f"dcut{i+1}"] = round(dv[i], 1); row[f"up{i+1}"] = pk["uptime_hrs"][i]
            w.writerow(row)

    p_pk = C["day_profiles"][C["peak_day"]]
    h_fields = [
        "hour", "demand_mw", "solar_mw", "net_demand_mw", "req_cap_110_mw",
        "gso_coal_mw", "gso_gas_mw", "gso_hydro_mw",
        "allon_cap_mw", "manual_cap_mw",
        "ga_cap_mw", "ga_supply_mw", "ga_coal_mw", "ga_gas_mw", "ga_hydro_mw",
        "aco_cap_mw", "aco_supply_mw", "aco_coal_mw", "aco_gas_mw", "aco_hydro_mw",
    ] + [f"ga_g{i+1}" for i in range(n)] + [f"aco_g{i+1}" for i in range(n)]

    with open(csv_24h, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=h_fields)
        w.writeheader()
        for t in range(24):
            row = {
                "hour": t, "demand_mw": round(p_pk["demand"][t], 2),
                "solar_mw": round(p_pk["solar"][t], 2), "net_demand_mw": round(p_pk["net"][t], 2),
                "req_cap_110_mw": round((1.0 + C["reserve_frac"]) * p_pk["net"][t], 2),
                "gso_coal_mw": round(p_pk["coal_act"][t], 2), "gso_gas_mw": round(p_pk["gas_act"][t], 2),
                "gso_hydro_mw": round(p_pk["hydro_act"][t], 2),
                "allon_cap_mw": round(pk_map["All-ON"]["cap_on"][t], 2),
                "manual_cap_mw": round(pk_map[C["manual_label"]]["cap_on"][t], 2),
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

    print(f"\nSaved -> {csv_hist}\nSaved -> {csv_sum}\nSaved -> {csv_24h}")

    if C["has_real_gso"]:
        with open(csv_31d, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "day", "is_train_day", "peak_demand_mw", "min_net_mw", "peak_net_mw",
                "gso_est_op_rm", "allon_total_rm", "manual_total_rm",
                "ga_total_rm", "ga_op_rm", "ga_unmet_mwh", "ga_res_def_mwh",
                "aco_total_rm", "aco_op_rm", "aco_unmet_mwh", "aco_res_def_mwh",
            ])
            for idx, day in enumerate(C["all_days"]):
                p = C["day_profiles"][day]
                gd = actual_gso_operating_rm(C, day)
                ao = v_all_map["All-ON"]["per_day"][idx]
                mn = v_all_map[C["manual_label"]]["per_day"][idx]
                ga = v_all_map["GA"]["per_day"][idx]
                ac = v_all_map["ACO"]["per_day"][idx]
                w.writerow([
                    day, 1 if day in C["train_days"] else 0,
                    round(max(p["demand"]),1), round(min(p["net"]),1), round(max(p["net"]),1),
                    round(gd["operating_rm"],2), round(ao["total_rm"],2), round(mn["total_rm"],2),
                    round(ga["total_rm"],2), round(ga["operating_rm"],2), round(ga["unmet_mwh"],2), round(ga["res_def_mwh"],2),
                    round(ac["total_rm"],2), round(ac["operating_rm"],2), round(ac["unmet_mwh"],2), round(ac["res_def_mwh"],2),
                ])
        print(f"Saved -> {csv_31d}")


if __name__ == "__main__":
    main()
