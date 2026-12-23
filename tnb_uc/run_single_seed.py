"""
run_single_seed.py — Stage 2: Transparent Single-Seed Run (Random vs GA vs ACO)
Prints to terminal:
  1. Exact 10-generator data table, 24h demand table, and District X power factors
  2. Exact equations used (40-bit decoding, Level-1 scheduling, Level-2 RM cost)
  3. Full epoch-by-epoch training log (ALL 30 epochs) for GA
  4. Full epoch-by-epoch training log (ALL 30 epochs) for ACO
  5. Direct RM cost breakdown + hour-by-hour (1..24) schedule verification
Saves:
  - tnb_uc/single_seed.csv              (all 30 epochs: Random, GA best/avg, ACO best/avg)
  - tnb_uc/single_seed_schedule_24h.csv (all 24 hours: Demand, Always-ON, GA, ACO)
"""

import csv
import math
import os
import random
import time
from uc_model import (
    N_BITS, N_GEN, HOURS, DEMAND, REQ_CAP, D_PEAK, D_AVG, TOTAL_INSTALLED_MW,
    DIVERSITY_FACTOR, LOAD_FACTOR, UTILIZATION_FACTOR, GEN_CLASS,
    P_MIN, P_MAX, A_FUEL, B_FUEL, C_FUEL, SU_RM, VOM_RM_MWH, LABOUR_RM_H,
    PEN_BLACKOUT_RM_MW, PEN_RESERVE_RM_MW, PEN_WASTE_RM_MW, PEN_SPILL_RM_MW,
    decode_b, total_cost_rm,
)

POP = 100
EPOCHS = 30
KEEP_TOP = 10   # top 10% survive; bottom 90% killed each epoch
SEED = 0
DIR = os.path.dirname(os.path.abspath(__file__))
EPOCH_CSV = os.path.join(DIR, "single_seed.csv")
SCHED_CSV = os.path.join(DIR, "single_seed_schedule_24h.csv")


def eval_bits(bits):
    return total_cost_rm(decode_b(bits), full=False)


def fmt_b(b_vec):
    return "[" + " ".join(f"{x:.2f}" for x in b_vec) + "]"


def print_model_spec():
    print("=" * 108)
    print("1. EXACT DATA USED (Kazarlis 1996 / Vaisakh 2011 Table 2 / Sarjiya 2015 Tables II-III + MY O&M Proxies)")
    print("=" * 108)
    print(f"{'Unit':<4} {'Class':<10} {'Pmin':>5} {'Pmax':>5} {'a(RM/h)':>8} {'b(RM/MWh)':>10} "
          f"{'c(RM/MW2h)':>11} {'SU(RM)':>7} {'VOM(/MWh)':>10} {'Lab(/h)':>8}")
    print("-" * 108)
    for i in range(N_GEN):
        print(f"G{i+1:<3d} {GEN_CLASS[i]:<10} {P_MIN[i]:5.0f} {P_MAX[i]:5.0f} {A_FUEL[i]:8.1f} "
              f"{B_FUEL[i]:10.2f} {C_FUEL[i]:11.5f} {SU_RM[i]:7.0f} {VOM_RM_MWH[i]:10.1f} {LABOUR_RM_H[i]:8.1f}")
    print("-" * 108)
    print(f"Total Cap={TOTAL_INSTALLED_MW:.0f} MW | Peak={D_PEAK:.0f} MW | Avg={D_AVG:.2f} MW | "
          f"DF={DIVERSITY_FACTOR:.3f} | LF={LOAD_FACTOR*100:.2f}% | UF={UTILIZATION_FACTOR*100:.2f}%")
    print("24h Demand D(t) [MW]: " + " ".join(f"H{t+1}:{int(DEMAND[t])}" for t in range(12)))
    print("                      " + " ".join(f"H{t+1}:{int(DEMAND[t])}" for t in range(12, 24)))

    print("\n" + "=" * 108)
    print("2. EXACT EQUATIONS EVALUATED AT EVERY CANDIDATE")
    print("=" * 108)
    print("  [Binary Decode]   40 bits -> 10 slices of 4 bits: q_i in {0..15}, b_i = q_i/15, D_cut_i = b_i*1500 = 100*q_i MW")
    print("  [Level 1 Sched]   Unit step u(x) = 1 if x >= 0 else 0")
    print("                    S(b,t) = sum_{i=1..10} u(D(t) - D_cut_i) * [ Pmin_i + alpha(t)*(Pmax_i - Pmin_i) ]")
    print("                    alpha(t) = clip((D(t) - sum(u_i*Pmin_i)) / sum(u_i*(Pmax_i - Pmin_i)), 0, 1)")
    print("  [Level 2 Cost]    C_total(b) = sum_{t=1..24} sum_{i=1..10} [ u_i*(a_i + b_fuel_i*G_i + c_i*G_i^2)")
    print("                               + SU_i*u_i*(1 - u_{i,t-1}) + VOM_i*G_i + LABOUR_i*u_i ]")
    print(f"                               + {PEN_BLACKOUT_RM_MW:.0f}*UnmetMW + {PEN_RESERVE_RM_MW:.0f}*ResDefMW "
          f"+ {PEN_WASTE_RM_MW:.0f}*WasteCapMW + {PEN_SPILL_RM_MW:.0f}*SpillMW   [RM/day]")


def run_random(seed, pop=POP, epochs=EPOCHS):
    rng = random.Random(seed)
    t0 = time.perf_counter()
    best_c, best_b = math.inf, None
    best_hist, avg_hist = [], []
    for _ in range(epochs):
        ep_costs = []
        for _ in range(pop):
            b = [rng.randint(0, 1) for _ in range(N_BITS)]
            c = eval_bits(b)
            ep_costs.append(c)
            if c < best_c:
                best_c, best_b = c, b[:]
        best_hist.append(best_c)
        avg_hist.append(sum(ep_costs) / pop)
    return best_c, best_b, best_hist, avg_hist, time.perf_counter() - t0


def run_ga_truncation(seed, pop=POP, epochs=EPOCHS, keep_top=KEEP_TOP, p_cross=0.85, p_mut=0.05):
    """GA: 100 candidates/epoch -> kill bottom 90% -> top 10% survive & breed 90 children."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    P = [[rng.randint(0, 1) for _ in range(N_BITS)] for _ in range(pop)]
    best_c, best_b = math.inf, None
    best_hist, avg_hist, top10_hist = [], [], []

    print("\n" + "=" * 108)
    print(f"3. GA TRAINING LOG (seed={seed}, POP={pop}, EPOCHS={epochs}, keep top {keep_top}/kill {pop-keep_top}, pc={p_cross}, pm={p_mut})")
    print("=" * 108)
    print(f"{'Ep':>3} {'Evals':>5} | {'BestSoFar(RM)':>14} {'EpBest(RM)':>13} {'Top10Avg(RM)':>14} {'PopAvg(RM)':>14} | Best b1..b10")
    print("-" * 108)

    for ep in range(epochs):
        costs = [eval_bits(ind) for ind in P]
        ranked = sorted(range(pop), key=lambda i: costs[i])
        ep_best = costs[ranked[0]]
        top10_avg = sum(costs[i] for i in ranked[:keep_top]) / keep_top
        pop_avg = sum(costs) / pop
        if ep_best < best_c:
            best_c, best_b = ep_best, P[ranked[0]][:]
        best_hist.append(best_c)
        avg_hist.append(pop_avg)
        top10_hist.append(top10_avg)

        print(f"{ep+1:3d} {(ep+1)*pop:5d} | {best_c:14,.2f} {ep_best:13,.2f} {top10_avg:14,.2f} {pop_avg:14,.2f} | {fmt_b(decode_b(best_b))}")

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

    return best_c, best_b, best_hist, avg_hist, top10_hist, time.perf_counter() - t0


def run_aco(seed, pop=POP, epochs=EPOCHS, keep_top=KEEP_TOP, rho=0.20, Q=1.0e6):
    """ACO: 40 bit-weight pairs (w0, w1), 100 ants/epoch, evaporate (1-rho), deposit Q/(C+1) on top 10."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    w0, w1 = [1.0] * N_BITS, [1.0] * N_BITS
    best_c, best_b = math.inf, None
    best_hist, avg_hist, top10_hist = [], [], []

    print("\n" + "=" * 108)
    print(f"4. ACO TRAINING LOG (seed={seed}, ANTS={pop}, EPOCHS={epochs}, deposit top {keep_top}, rho={rho}, Q={Q:.0e})")
    print("=" * 108)
    print(f"{'Ep':>3} {'Evals':>5} | {'BestSoFar(RM)':>14} {'EpBest(RM)':>13} {'Top10Avg(RM)':>14} {'AntAvg(RM)':>14} | Best b1..b10")
    print("-" * 108)

    for ep in range(epochs):
        ants, costs = [], []
        for _ in range(pop):
            b = [1 if rng.random() < (w1[j] / (w0[j] + w1[j])) else 0 for j in range(N_BITS)]
            c = eval_bits(b)
            ants.append(b)
            costs.append(c)
        ranked = sorted(range(pop), key=lambda i: costs[i])
        ep_best = costs[ranked[0]]
        top10_avg = sum(costs[i] for i in ranked[:keep_top]) / keep_top
        ant_avg = sum(costs) / pop
        if ep_best < best_c:
            best_c, best_b = ep_best, ants[ranked[0]][:]
        best_hist.append(best_c)
        avg_hist.append(ant_avg)
        top10_hist.append(top10_avg)

        print(f"{ep+1:3d} {(ep+1)*pop:5d} | {best_c:14,.2f} {ep_best:13,.2f} {top10_avg:14,.2f} {ant_avg:14,.2f} | {fmt_b(decode_b(best_b))}")

        for j in range(N_BITS):
            w0[j] = max(0.05, w0[j] * (1.0 - rho))
            w1[j] = max(0.05, w1[j] * (1.0 - rho))
        for idx in ranked[:keep_top]:
            dep = Q / (costs[idx] + 1.0)
            for j in range(N_BITS):
                if ants[idx][j] == 1:
                    w1[j] += dep
                else:
                    w0[j] += dep

    return best_c, best_b, best_hist, avg_hist, top10_hist, time.perf_counter() - t0


if __name__ == "__main__":
    print_model_spec()

    all_on_inf = total_cost_rm((0.0,) * N_GEN, full=True)
    r_c, r_b, r_best, r_avg, r_t = run_random(SEED)
    g_c, g_b, g_best, g_avg, g_t10, g_t = run_ga_truncation(SEED)
    a_c, a_b, a_best, a_avg, a_t10, a_t = run_aco(SEED)

    g_inf = total_cost_rm(decode_b(g_b), full=True)
    a_inf = total_cost_rm(decode_b(a_b), full=True)
    r_inf = total_cost_rm(decode_b(r_b), full=True)

    # 5. Summary comparison table
    print("\n" + "=" * 108)
    print(f"5. FINAL COST & UPTIME COMPARISON (seed={SEED}, exact budget = {POP*EPOCHS} evaluations)")
    print("=" * 108)
    print(f"{'Method':<12} | {'Fuel(RM)':>9} {'Maint(RM)':>9} {'Lab(RM)':>7} {'SU(RM)':>6} "
          f"| {'UpHrs':>5} {'WasteMW':>7} {'DefMW':>5} | {'Total RM':>12} {'Time(s)':>7}")
    print("-" * 108)
    for name, b_vec, inf, tm in [
        ("All-ON b=0", (0.0,) * N_GEN, all_on_inf, 0.0),
        ("Random 40b", decode_b(r_b), r_inf, r_t),
        ("ACO (top10)", decode_b(a_b), a_inf, a_t),
        ("GA (top10)", decode_b(g_b), g_inf, g_t),
    ]:
        def_mw = inf["unmet_mwh"] + inf["res_def_mwh"] + inf["spill_mwh"]
        print(f"{name:<12} | {inf['fuel_rm']:9.0f} {inf['maint_rm']:9.0f} {inf['labour_rm']:7.0f} "
              f"{inf['startup_rm']:6.0f} | {inf['total_uptime_h']:5d} {inf['waste_cap_mwh']:7.0f} "
              f"{def_mw:5.0f} | {inf['total_rm']:12,.2f} {tm:7.4f}")

    print("\n--- ENGINEER-READABLE CHROMOSOME -> DECIMAL -> CUT-IN MW TABLE (GA vs ACO) ---")
    print(f"  GA  40-bit chromosome : " + " ".join("".join(str(x) for x in g_b[4*i:4*i+4]) for i in range(N_GEN)))
    print(f"  ACO 40-bit chromosome : " + " ".join("".join(str(x) for x in a_b[4*i:4*i+4]) for i in range(N_GEN)))
    print(f"\n  {'Unit':<4} {'Class':<10} | {'GA Bits':<7} {'q_i':>3} {'b_i':>6} {'CutIn(MW)':>9} {'Up':>3} | "
          f"{'ACO Bits':<8} {'q_i':>3} {'b_i':>6} {'CutIn(MW)':>9} {'Up':>3}")
    print("  " + "-" * 86)
    gb_vec, ab_vec = decode_b(g_b), decode_b(a_b)
    for i in range(N_GEN):
        gs = "".join(str(x) for x in g_b[4*i:4*i+4])
        as_ = "".join(str(x) for x in a_b[4*i:4*i+4])
        gq = int(gs, 2)
        aq = int(as_, 2)
        print(f"  G{i+1:<3d} {GEN_CLASS[i]:<10} | {gs:<7} {gq:3d} {gb_vec[i]:6.3f} {gb_vec[i]*D_PEAK:9.1f} {g_inf['uptime_hrs'][i]:2d}h | "
              f"{as_:<8} {aq:3d} {ab_vec[i]:6.3f} {ab_vec[i]*D_PEAK:9.1f} {a_inf['uptime_hrs'][i]:2d}h")

    print("\n--- EXPLICIT DIRECT SCHEDULING EQUATIONS FOR ALL 4 METHODS (EE UNIT-STEP FORM) ---")
    print("  Unit step u(x) = 1 for x >= 0, else 0;  D = D(t) [MW];  a = alpha(t) in [0, 1]")
    for name, b_vec, inf in [
        ("All-ON", (0.0,) * N_GEN, all_on_inf),
        ("Random", decode_b(r_b), r_inf),
        ("ACO   ", ab_vec, a_inf),
        ("GA    ", gb_vec, g_inf),
    ]:
        terms = " + ".join(
            f"u(D-{b_vec[i]*D_PEAK:.0f})[{P_MIN[i]:.0f}+{P_MAX[i]-P_MIN[i]:.0f}a]"
            for i in range(N_GEN)
        )
        print(f"  [{name}] C = RM {inf['total_rm']:12,.2f}")
        print(f"           S(t) = {terms}")

    # 6. Hour-by-hour 24h schedule comparison
    print("\n" + "=" * 108)
    print("6. HOUR-BY-HOUR 24H SCHEDULE AUDIT (GA BEST vs ACO BEST)")
    print("=" * 108)
    print(f"{'Hr':>2} {'D(t)':>5} {'1.1D':>5} | {'GA u1..u10':<10} {'GA_Cap':>6} {'GA_S':>5} {'GA_Wst':>6} "
          f"| {'ACO u1..u10':<11} {'ACO_Cap':>7} {'ACO_S':>5} {'ACO_Wst':>7}")
    print("-" * 108)
    sched_rows = []
    for t in range(HOURS):
        gu = "".join(str(x) for x in g_inf["u_mat"][t])
        au = "".join(str(x) for x in a_inf["u_mat"][t])
        gw = max(0.0, g_inf["cap_on"][t] - REQ_CAP[t])
        aw = max(0.0, a_inf["cap_on"][t] - REQ_CAP[t])
        print(f"{t+1:2d} {DEMAND[t]:5.0f} {REQ_CAP[t]:5.0f} | {gu:<10} {g_inf['cap_on'][t]:6.0f} "
              f"{g_inf['s_tot'][t]:5.0f} {gw:6.0f} | {au:<11} {a_inf['cap_on'][t]:7.0f} "
              f"{a_inf['s_tot'][t]:5.0f} {aw:7.0f}")
        sched_rows.append({
            "hour": t + 1, "demand_mw": DEMAND[t], "req_cap_mw": REQ_CAP[t],
            "all_on_cap_mw": all_on_inf["cap_on"][t],
            "ga_cap_mw": g_inf["cap_on"][t], "ga_gen_mw": round(g_inf["s_tot"][t], 2), "ga_waste_mw": round(gw, 2),
            "aco_cap_mw": a_inf["cap_on"][t], "aco_gen_mw": round(a_inf["s_tot"][t], 2), "aco_waste_mw": round(aw, 2),
            **{f"ga_u{i+1}": g_inf["u_mat"][t][i] for i in range(N_GEN)},
            **{f"ga_mw{i+1}": round(g_inf["g_mat"][t][i], 1) for i in range(N_GEN)},
            **{f"aco_u{i+1}": a_inf["u_mat"][t][i] for i in range(N_GEN)},
            **{f"aco_mw{i+1}": round(a_inf["g_mat"][t][i], 1) for i in range(N_GEN)},
        })

    # Save CSVs (all plotting reads strictly from these CSVs)
    epoch_rows = []
    for ep in range(EPOCHS):
        epoch_rows.append({
            "epoch": ep + 1, "evals": (ep + 1) * POP,
            "all_on_rm": round(all_on_inf["total_rm"], 2),
            "random_best_rm": round(r_best[ep], 2), "random_avg_rm": round(r_avg[ep], 2),
            "ga_best_rm": round(g_best[ep], 2), "ga_top10_rm": round(g_t10[ep], 2), "ga_avg_rm": round(g_avg[ep], 2),
            "aco_best_rm": round(a_best[ep], 2), "aco_top10_rm": round(a_t10[ep], 2), "aco_avg_rm": round(a_avg[ep], 2),
        })
    with open(EPOCH_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        w.writeheader()
        w.writerows(epoch_rows)

    with open(SCHED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sched_rows[0].keys()))
        w.writeheader()
        w.writerows(sched_rows)

    # Also save final per-generator binary nibbles, decimal q_i, b_i, uptime & cost breakdown CSV
    summary_csv = os.path.join(DIR, "single_seed_summary.csv")
    sum_rows = []
    for name, raw_bits, b_vec, inf in [
        ("All-ON", [0] * N_BITS, (0.0,) * N_GEN, all_on_inf),
        ("Random", r_b, decode_b(r_b), r_inf),
        ("ACO", a_b, decode_b(a_b), a_inf),
        ("GA", g_b, decode_b(g_b), g_inf),
    ]:
        nibbles = ["".join(str(x) for x in raw_bits[4*i:4*i+4]) for i in range(N_GEN)]
        sum_rows.append({
            "method": name,
            "bits_40": " ".join(nibbles),
            "fuel_rm": round(inf["fuel_rm"], 2), "maint_rm": round(inf["maint_rm"], 2),
            "labour_rm": round(inf["labour_rm"], 2), "startup_rm": round(inf["startup_rm"], 2),
            "penalty_rm": round(inf["penalty_rm"], 2), "total_rm": round(inf["total_rm"], 2),
            "total_uptime_h": inf["total_uptime_h"], "waste_cap_mwh": round(inf["waste_cap_mwh"], 1),
            **{f"bin{i+1}": nibbles[i] for i in range(N_GEN)},
            **{f"q{i+1}": int(nibbles[i], 2) for i in range(N_GEN)},
            **{f"b{i+1}": round(b_vec[i], 4) for i in range(N_GEN)},
            **{f"up{i+1}": inf["uptime_hrs"][i] for i in range(N_GEN)},
        })
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print(f"\nSaved CSVs:\n  1) {EPOCH_CSV}\n  2) {SCHED_CSV}\n  3) {summary_csv}")
