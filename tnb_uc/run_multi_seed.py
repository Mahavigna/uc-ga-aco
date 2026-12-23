"""
run_multi_seed.py — Stage 3: Full Rubric Experimental Suite (20 Seeds + Parameter Study)
Reuses the exact Stage-1 model (uc_model.py) and Stage-2 operators:
  - Shared 40-bit binary encoding (10 generators x 4 bits -> b_1 .. b_10 in [0, 1])
  - Shared evaluation budget: POP = 100 x EPOCHS = 30 = 3,000 evaluations per run
  - 20 independent random seeds: SEEDS = 0..19
  - Baselines: All-ON (b=0), Manual Guess 1, and Random 40-bit Search (3,000 evals)
  - Parameter study (20 seeds each, same 3,000-eval budget):
      * GA  mutation rate p_mut in [0.005, 0.02, 0.05, 0.10, 0.20]
      * ACO evaporation rate rho in [0.05, 0.10, 0.20, 0.40, 0.60]

Writes CSVs (all Stage-3 plots read strictly from these CSVs):
  - tnb_uc/stage3_per_seed.csv
  - tnb_uc/stage3_convergence.csv
  - tnb_uc/stage3_param_ga.csv
  - tnb_uc/stage3_param_aco.csv
  - tnb_uc/stage3_best20_summary.csv
"""

import csv
import math
import os
import random
import time
import numpy as np
from uc_model import (
    N_BITS, N_GEN, D_PEAK, GEN_CLASS, P_MIN, P_MAX,
    DIVERSITY_FACTOR, LOAD_FACTOR, UTILIZATION_FACTOR,
    decode_b, total_cost_rm,
)

POP = 100
EPOCHS = 30
KEEP_TOP = 10
BUDGET = POP * EPOCHS   # 3,000 exact evaluations per run
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))  # 0, 1, ..., 19

GA_DEFAULT_PCROSS = 0.85
GA_DEFAULT_PMUT   = 0.05
ACO_DEFAULT_RHO   = 0.20
ACO_DEFAULT_Q     = 1.0e6

GA_PMUT_GRID = [0.005, 0.02, 0.05, 0.10, 0.20]
ACO_RHO_GRID = [0.05, 0.10, 0.20, 0.40, 0.60]

MANUAL_GUESS_B = (0.00, 0.00, 0.60, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)

DIR = os.path.dirname(os.path.abspath(__file__))


def eval_bits(bits):
    return total_cost_rm(decode_b(bits), full=False)


def run_random(seed, pop=POP, epochs=EPOCHS):
    rng = random.Random(int(seed))
    t0 = time.perf_counter()
    best_c, best_b, hist = math.inf, None, []
    n_evals = 0
    for _ in range(epochs):
        for _ in range(pop):
            b = [rng.randint(0, 1) for _ in range(N_BITS)]
            c = eval_bits(b)
            n_evals += 1
            if c < best_c:
                best_c, best_b = c, b[:]
        hist.append(best_c)
    assert n_evals == pop * epochs
    return best_c, best_b, hist, time.perf_counter() - t0


def run_ga(seed, pop=POP, epochs=EPOCHS, keep_top=KEEP_TOP,
           p_cross=GA_DEFAULT_PCROSS, p_mut=GA_DEFAULT_PMUT):
    """Truncation GA: 100 candidates/epoch -> keep top 10%, kill bottom 90%, refill 90."""
    rng = random.Random(int(seed))
    t0 = time.perf_counter()
    P = [[rng.randint(0, 1) for _ in range(N_BITS)] for _ in range(pop)]
    best_c, best_b, hist = math.inf, None, []
    n_evals = 0

    for ep in range(epochs):
        costs = [eval_bits(ind) for ind in P]
        n_evals += pop
        ranked = sorted(range(pop), key=lambda i: costs[i])
        if costs[ranked[0]] < best_c:
            best_c, best_b = costs[ranked[0]], P[ranked[0]][:]
        hist.append(best_c)
        if ep == epochs - 1:
            break

        survivors = [P[i][:] for i in ranked[:keep_top]]
        nxt = [s[:] for s in survivors]
        while len(nxt) < pop:
            p1 = survivors[rng.randrange(keep_top)]
            p2 = survivors[rng.randrange(keep_top)]
            if rng.random() < p_cross:
                m = rng.randint(1, N_BITS - 1)
                c1, c2 = p1[:m] + p2[m:], p2[:m] + p1[m:]
            else:
                c1, c2 = p1[:], p2[:]
            for ch in (c1, c2):
                for j in range(N_BITS):
                    if rng.random() < p_mut:
                        ch[j] ^= 1
                nxt.append(ch)
                if len(nxt) == pop:
                    break
        P = nxt

    assert n_evals == pop * epochs
    return best_c, best_b, hist, time.perf_counter() - t0


def run_aco(seed, pop=POP, epochs=EPOCHS, keep_top=KEEP_TOP,
            rho=ACO_DEFAULT_RHO, Q=ACO_DEFAULT_Q):
    """Bit-Slot ACO: 40 pairs (w0, w1), 100 ants/epoch, evaporate (1-rho), deposit Q/(C+1) on top 10."""
    rng = random.Random(int(seed))
    t0 = time.perf_counter()
    w0, w1 = [1.0] * N_BITS, [1.0] * N_BITS
    best_c, best_b, hist = math.inf, None, []
    n_evals = 0

    for _ in range(epochs):
        ants, costs = [], []
        for _ in range(pop):
            b = [1 if rng.random() < (w1[j] / (w0[j] + w1[j])) else 0 for j in range(N_BITS)]
            c = eval_bits(b)
            n_evals += 1
            ants.append(b)
            costs.append(c)
            if c < best_c:
                best_c, best_b = c, b[:]
        hist.append(best_c)

        for j in range(N_BITS):
            w0[j] = max(0.05, w0[j] * (1.0 - rho))
            w1[j] = max(0.05, w1[j] * (1.0 - rho))
        top_idx = sorted(range(pop), key=lambda i: costs[i])[:keep_top]
        for idx in top_idx:
            dep = Q / (costs[idx] + 1.0)
            for j in range(N_BITS):
                if ants[idx][j] == 1:
                    w1[j] += dep
                else:
                    w0[j] += dep

    assert n_evals == pop * epochs
    return best_c, best_b, hist, time.perf_counter() - t0


def write_csv(filename, rows):
    path = os.path.join(DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def summarize(runs):
    costs = np.array([r[0] for r in runs], dtype=np.float64)
    times = np.array([r[3] for r in runs], dtype=np.float64)
    return float(costs.min()), float(costs.mean()), float(costs.std(ddof=1)), float(costs.max()), float(times.mean())


if __name__ == "__main__":
    t_all = time.perf_counter()

    print("=" * 104)
    print(f"STAGE 3: EEM349 20-SEED BENCHMARK & PARAMETER STUDY (Seeds 0..{N_SEEDS-1}, Budget = {POP}x{EPOCHS} = {BUDGET} evals)")
    print(f"District X: DF={DIVERSITY_FACTOR:.3f}, LF={LOAD_FACTOR*100:.2f}%, UF={UTILIZATION_FACTOR*100:.2f}%  |  40-Bit Space = 2^40")
    print("=" * 104)

    # Fixed baselines
    all_on_inf = total_cost_rm((0.0,) * N_GEN, full=True)
    guess_inf  = total_cost_rm(MANUAL_GUESS_B, full=True)

    # 1. Main 20-seed runs (exact same seeds 0..19 and budget 3,000)
    print("\n[1] Running 20 independent seeds for Random, ACO (rho=0.20), and GA (p_mut=0.05)...")
    rnd_runs = [run_random(s) for s in SEEDS]
    aco_runs = [run_aco(s, rho=ACO_DEFAULT_RHO) for s in SEEDS]
    ga_runs  = [run_ga(s, p_mut=GA_DEFAULT_PMUT) for s in SEEDS]

    print(f"\n  {'Seed':>4} | {'Random (RM)':>14} {'ACO (RM)':>14} {'GA (RM)':>14} | {'Winner':<6} {'GA-ACO Diff(RM)':>16}")
    print("  " + "-" * 78)
    per_seed_rows = []
    ga_wins, aco_wins = 0, 0
    for i, s in enumerate(SEEDS):
        rc, ac, gc = rnd_runs[i][0], aco_runs[i][0], ga_runs[i][0]
        diff = gc - ac
        win = "GA" if gc < ac else ("ACO" if ac < gc else "TIE")
        if win == "GA":
            ga_wins += 1
        elif win == "ACO":
            aco_wins += 1
        print(f"  {s:4d} | {rc:14,.2f} {ac:14,.2f} {gc:14,.2f} | {win:<6} {diff:+16,.2f}")
        per_seed_rows.append({
            "seed": s,
            "all_on_rm": round(all_on_inf["total_rm"], 2),
            "manual_guess_rm": round(guess_inf["total_rm"], 2),
            "random_rm": round(rc, 2), "aco_rm": round(ac, 2), "ga_rm": round(gc, 2),
            "random_time_s": round(rnd_runs[i][3], 5),
            "aco_time_s": round(aco_runs[i][3], 5),
            "ga_time_s": round(ga_runs[i][3], 5),
            "winner_ga_vs_aco": win,
        })

    print("\n=== MAIN 20-SEED SUMMARY STATISTICS (REQUIRED BY RUBRIC) ===")
    print(f"  {'Method':<22} | {'Best (RM)':>13} {'Mean (RM)':>13} {'Std (RM)':>10} {'Worst (RM)':>13} {'MeanTime(s)':>11}")
    print("  " + "-" * 94)
    print(f"  {'All-ON (b=0)':<22} | {all_on_inf['total_rm']:13,.2f} {all_on_inf['total_rm']:13,.2f} {0.0:10,.2f} {all_on_inf['total_rm']:13,.2f} {'0.0000':>11}")
    print(f"  {'Manual Guess 1':<22} | {guess_inf['total_rm']:13,.2f} {guess_inf['total_rm']:13,.2f} {0.0:10,.2f} {guess_inf['total_rm']:13,.2f} {'0.0000':>11}")
    for lbl, runs in [("Random 40-bit", rnd_runs),
                      (f"ACO (rho={ACO_DEFAULT_RHO:.2f})", aco_runs),
                      (f"GA (p_mut={GA_DEFAULT_PMUT:.2f})", ga_runs)]:
        b, mu, sd, wr, tm = summarize(runs)
        print(f"  {lbl:<22} | {b:13,.2f} {mu:13,.2f} {sd:10,.2f} {wr:13,.2f} {tm:11.4f}")
    print(f"\n  Head-to-Head Across 20 Seeds: GA beat ACO on {ga_wins}/20 seeds | ACO beat GA on {aco_wins}/20 seeds")

    # Convergence curves averaged across all 20 seeds
    rnd_mat = np.array([r[2] for r in rnd_runs], dtype=np.float64)
    aco_mat = np.array([r[2] for r in aco_runs], dtype=np.float64)
    ga_mat  = np.array([r[2] for r in ga_runs], dtype=np.float64)
    conv_rows = []
    for ep in range(EPOCHS):
        conv_rows.append({
            "epoch": ep + 1, "evals": (ep + 1) * POP,
            "all_on_rm": round(all_on_inf["total_rm"], 2),
            "manual_guess_rm": round(guess_inf["total_rm"], 2),
            "random_mean": round(float(rnd_mat[:, ep].mean()), 2),
            "random_std":  round(float(rnd_mat[:, ep].std(ddof=1)), 2),
            "aco_mean":    round(float(aco_mat[:, ep].mean()), 2),
            "aco_std":     round(float(aco_mat[:, ep].std(ddof=1)), 2),
            "ga_mean":     round(float(ga_mat[:, ep].mean()), 2),
            "ga_std":      round(float(ga_mat[:, ep].std(ddof=1)), 2),
        })

    # 2. Parameter Study: GA p_mut sweep (20 seeds each, same 3,000-eval budget)
    print("\n" + "=" * 104)
    print("[2] PARAMETER STUDY — GA Mutation Rate p_mut (20 Seeds Each, Budget = 3,000 Evals)")
    print("=" * 104)
    print(f"  {'p_mut':>7} | {'Best (RM)':>13} {'Mean (RM)':>13} {'Std (RM)':>10} {'Worst (RM)':>13} {'MeanTime(s)':>11}")
    print("  " + "-" * 78)
    ga_param_rows = []
    for pm in GA_PMUT_GRID:
        runs = ga_runs if abs(pm - GA_DEFAULT_PMUT) < 1e-12 else [run_ga(s, p_mut=pm) for s in SEEDS]
        b, mu, sd, wr, tm = summarize(runs)
        print(f"  {pm:7.3f} | {b:13,.2f} {mu:13,.2f} {sd:10,.2f} {wr:13,.2f} {tm:11.4f}")
        ga_param_rows.append({
            "p_mut": pm, "best_rm": round(b, 2), "mean_rm": round(mu, 2),
            "std_rm": round(sd, 2), "worst_rm": round(wr, 2), "mean_time_s": round(tm, 5),
        })

    # 3. Parameter Study: ACO rho sweep (20 seeds each, same 3,000-eval budget)
    print("\n" + "=" * 104)
    print("[3] PARAMETER STUDY — ACO Evaporation Rate rho (20 Seeds Each, Budget = 3,000 Evals)")
    print("=" * 104)
    print(f"  {'rho':>7} | {'Best (RM)':>13} {'Mean (RM)':>13} {'Std (RM)':>10} {'Worst (RM)':>13} {'MeanTime(s)':>11}")
    print("  " + "-" * 78)
    aco_param_rows = []
    for rh in ACO_RHO_GRID:
        runs = aco_runs if abs(rh - ACO_DEFAULT_RHO) < 1e-12 else [run_aco(s, rho=rh) for s in SEEDS]
        b, mu, sd, wr, tm = summarize(runs)
        print(f"  {rh:7.2f} | {b:13,.2f} {mu:13,.2f} {sd:10,.2f} {wr:13,.2f} {tm:11.4f}")
        aco_param_rows.append({
            "rho": rh, "best_rm": round(b, 2), "mean_rm": round(mu, 2),
            "std_rm": round(sd, 2), "worst_rm": round(wr, 2), "mean_time_s": round(tm, 5),
        })

    # 4. Overall Best Solutions Across All 20 Seeds (with EE Unit-Step Equations)
    best_rnd_r = min(rnd_runs, key=lambda r: r[0])
    best_aco_r = min(aco_runs, key=lambda r: r[0])
    best_ga_r  = min(ga_runs,  key=lambda r: r[0])

    print("\n" + "=" * 104)
    print("[4] OVERALL BEST 20-SEED CHROMOSOMES & DIRECT EE UNIT-STEP EQUATIONS")
    print("=" * 104)
    best20_rows = []
    for name, raw_bits in [
        ("All-ON", [0] * N_BITS),
        ("Random", best_rnd_r[1]),
        ("ACO",    best_aco_r[1]),
        ("GA",     best_ga_r[1]),
    ]:
        b_vec = decode_b(raw_bits)
        inf = total_cost_rm(b_vec, full=True)
        nibbles = ["".join(str(x) for x in raw_bits[4*i:4*i+4]) for i in range(N_GEN)]
        terms = " + ".join(
            f"u(D-{b_vec[i]*D_PEAK:.0f})[{P_MIN[i]:.0f}+{P_MAX[i]-P_MIN[i]:.0f}a]"
            for i in range(N_GEN)
        )
        print(f"  [{name:<6}] Total = RM {inf['total_rm']:12,.2f} | Fuel={inf['fuel_rm']:,.0f} Maint={inf['maint_rm']:,.0f} "
              f"Lab={inf['labour_rm']:,.0f} SU={inf['startup_rm']:,.0f} | Up={inf['total_uptime_h']}h Waste={inf['waste_cap_mwh']:,.0f} MWh Def={inf['unmet_mwh']+inf['res_def_mwh']:.0f} MW")
        print(f"           40-bit = {' '.join(nibbles)}")
        print(f"           S(t)   = {terms}")
        best20_rows.append({
            "method": name,
            "bits_40": " ".join(nibbles),
            "fuel_rm": round(inf["fuel_rm"], 2), "maint_rm": round(inf["maint_rm"], 2),
            "labour_rm": round(inf["labour_rm"], 2), "startup_rm": round(inf["startup_rm"], 2),
            "penalty_rm": round(inf["penalty_rm"], 2), "total_rm": round(inf["total_rm"], 2),
            "total_uptime_h": inf["total_uptime_h"], "waste_cap_mwh": round(inf["waste_cap_mwh"], 1),
            "deficit_mw": round(inf["unmet_mwh"] + inf["res_def_mwh"] + inf["spill_mwh"], 1),
            **{f"bin{i+1}": nibbles[i] for i in range(N_GEN)},
            **{f"q{i+1}": int(nibbles[i], 2) for i in range(N_GEN)},
            **{f"b{i+1}": round(b_vec[i], 4) for i in range(N_GEN)},
            **{f"up{i+1}": inf["uptime_hrs"][i] for i in range(N_GEN)},
        })

    # Write all 5 CSVs
    p1 = write_csv("stage3_per_seed.csv", per_seed_rows)
    p2 = write_csv("stage3_convergence.csv", conv_rows)
    p3 = write_csv("stage3_param_ga.csv", ga_param_rows)
    p4 = write_csv("stage3_param_aco.csv", aco_param_rows)
    p5 = write_csv("stage3_best20_summary.csv", best20_rows)

    print(f"\nCompleted full Stage 3 suite in {time.perf_counter() - t_all:.2f} s. Saved CSVs:")
    for p in (p1, p2, p3, p4, p5):
        print(f"  -> {p}")
