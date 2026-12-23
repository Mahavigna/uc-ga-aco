import time
import numpy as np

# =============================================================================
# 1. DISTRICT X DEMAND DATA & 10-UNIT GENERATOR TABLE (Kazarlis + Malaysian O&M)
# =============================================================================
HOURS = 24
N_GEN = 10
BITS_PER_GEN = 4
N_BITS = N_GEN * BITS_PER_GEN    # 40-bit binary string -> 2^40 = 1.10e12 states

POP = 100                        # 100 candidates per epoch
ITERS = 50                       # 50 epochs (exact same 5,000-eval budget for all)
BUDGET = POP * ITERS
KEEP_TOP = 10                    # Kill bottom 90%, keep top 10% (10 elites)

# 24-hour demand profile D(t) in MW (Kazarlis 10-unit / TNB sample node)
DEMAND = np.array([
    700, 750, 850, 950, 1000, 1100, 1150, 1200,
    1300, 1400, 1450, 1500, 1400, 1300, 1200, 1050,
    1000, 1100, 1200, 1400, 1300, 1100, 900, 800,
], dtype=np.float64)
D_PEAK = float(DEMAND.max())
D_NORM = DEMAND / D_PEAK         # normalized demand d(t) in [0.467, 1.000]
REQ_CAP = 1.10 * DEMAND          # demand + mandatory 10% spinning reserve

# Columns:
# [0]Pmin, [1]Pmax, [2]a(RM/h), [3]b(RM/MWh), [4]c(RM/MW^2h), [5]SU(RM),
# [6]OM_var(RM/MWh), [7]OM_hr(RM/h), [8]Lab_hr(RM/h)
GENS = np.array([
    # Pmin Pmax     a      b        c      SU  OM_v  OM_h  Lab_h
    [150,  455, 1000.0, 16.19, 0.00048, 4500.0,  8.0, 350.0, 450.0],  # G1 Base
    [150,  455,  970.0, 17.26, 0.00031, 5000.0,  8.5, 350.0, 450.0],  # G2 Base
    [ 20,  130,  700.0, 16.60, 0.00200,  550.0, 11.0, 200.0, 250.0],  # G3 Mid
    [ 20,  130,  680.0, 16.50, 0.00211,  560.0, 11.0, 200.0, 250.0],  # G4 Mid
    [ 25,  162,  450.0, 19.70, 0.00398,  900.0, 12.0, 220.0, 260.0],  # G5 Mid
    [ 20,   80,  370.0, 22.26, 0.00712,  170.0, 15.0, 140.0, 160.0],  # G6 Cycle
    [ 25,   85,  480.0, 27.74, 0.00079,  260.0, 15.5, 140.0, 160.0],  # G7 Cycle
    [ 10,   55,  660.0, 25.92, 0.00413,   30.0, 17.0, 110.0, 120.0],  # G8 Peak
    [ 10,   55,  665.0, 27.27, 0.00222,   30.0, 17.5, 110.0, 120.0],  # G9 Peak
    [ 10,   55,  670.0, 27.79, 0.00173,   30.0, 18.0, 110.0, 120.0],  # G10 Peak
], dtype=np.float64)

P_MIN  = GENS[:, 0]
P_MAX  = GENS[:, 1]
A, B, C = GENS[:, 2], GENS[:, 3], GENS[:, 4]
SU     = GENS[:, 5]
OM_VAR = GENS[:, 6]
OM_HR  = GENS[:, 7]
LAB_HR = GENS[:, 8]

INIT_U = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)

# Merit order of online generators by total marginal variable cost (fuel + var O&M)
MERIT = np.argsort(B + OM_VAR)

# 4-bit unsigned integer (0..15) -> cut-in threshold LUT
# 0 = Always ON (0.00), 1..14 = active band [0.50..1.00], 15 = Always OFF (1.05)
CUTIN_LUT = np.concatenate(([0.0], np.linspace(0.50, 1.00, 14), [1.05]))
NIBBLE_W = np.array([8, 4, 2, 1], dtype=np.int32)

# Penalty rates (RM)
W_WASTE = 15.0       # RM per MWh of excess spinning capacity ABOVE 1.10 * D(t)
W_RES   = 10000.0    # RM per MW of spinning reserve shortfall (hard constraint)
W_UNMET = 50000.0    # RM per MW of blackout / unmet demand (hard constraint)


# =============================================================================
# 2. DECODER, SCHEDULING EQUATION & MONOLITHIC RM COST FUNCTION
# =============================================================================
def decode_40bits(bits):
    """Decode 40 bits (10 x 4-bit nibbles) -> 10 cut-in thresholds b_vec."""
    nibbles = bits.reshape(N_GEN, BITS_PER_GEN) @ NIBBLE_W   # integers 0..15
    return CUTIN_LUT[nibbles]


def eval_schedule(b_vec, full_report=False):
    """
    1) Scheduling equation: u_i(t) = 1 iff D(t)/D_peak >= b_i.
    2) Real-time merit-order dispatch within [P_min, P_max] for online units.
    3) Monolithic 24-hour Ringgit Malaysia (RM) cost function.
    """
    # u[t, i] = 1 if normalized demand meets generator i's cut-in threshold b_i
    u = (D_NORM[:, None] >= b_vec[None, :]).astype(np.int8)  # shape (24, 10)

    # Hourly capacity & reserve check
    cap_on = u @ P_MAX
    pmin_on = u @ P_MIN

    # Merit-order dispatch across online units (cheapest b_i + OM_var_i loads first)
    p = u * P_MIN[None, :]
    rem = np.maximum(0.0, DEMAND - pmin_on)
    for g in MERIT:
        headroom = u[:, g] * (P_MAX[g] - P_MIN[g])
        add = np.minimum(rem, headroom)
        p[:, g] += add
        rem -= add

    # Constraint violations & wasted spinning capacity (strictly ABOVE 10% reserve)
    unmet_mw = float(rem.sum() + np.maximum(0.0, pmin_on - DEMAND).sum())
    res_def_mw = float(np.maximum(0.0, REQ_CAP - cap_on).sum())
    waste_mwh = float(np.maximum(0.0, cap_on - REQ_CAP).sum())

    # Monolithic RM cost components
    fuel_rm  = float(np.sum(u * (A + B * p + C * p * p)))
    maint_rm = float(np.sum(u * OM_HR + OM_VAR * p))
    lab_rm   = float(np.sum(u * LAB_HR))

    u_ext = np.vstack([INIT_U, u])
    starts = (u_ext[1:] == 1) & (u_ext[:-1] == 0)
    su_rm = float(np.sum(starts * SU))

    waste_rm = W_WASTE * waste_mwh
    pen_rm   = W_UNMET * unmet_mw + W_RES * res_def_mw
    total_rm = fuel_rm + maint_rm + lab_rm + su_rm + waste_rm + pen_rm

    if not full_report:
        return total_rm

    return total_rm, {
        "total": total_rm,
        "fuel": fuel_rm,
        "maint": maint_rm,
        "lab": lab_rm,
        "su": su_rm,
        "uptime_vec": u.sum(axis=0),
        "up_hrs": int(u.sum()),
        "waste_mwh": waste_mwh,
        "unmet_mw": unmet_mw,
        "res_def_mw": res_def_mw,
        "b_vec": b_vec,
    }


def eval_bits(bits):
    return eval_schedule(decode_40bits(bits), full_report=False)


# =============================================================================
# 3. RANDOM, TRUNCATION GA (KEEP TOP 10%, KILL 90%), AND MATCHED-BUDGET ACO
# =============================================================================
def fmt_b(b_vec):
    return " ".join(f"{'OFF' if x > 1.0 else f'{x:.2f}'}" for x in b_vec)


def run_random(seed):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_c, best_bits = np.inf, None
    curve = np.empty(ITERS)
    evals = 0
    for ep in range(ITERS):
        for _ in range(POP):
            bits = rng.integers(0, 2, size=N_BITS, dtype=np.uint8)
            c = eval_bits(bits)
            evals += 1
            if c < best_c:
                best_c, best_bits = c, bits.copy()
        curve[ep] = best_c
    assert evals == BUDGET
    return best_c, time.perf_counter() - t0, curve, best_bits


def run_ga(seed, p_mut=0.05, verbose=True):
    """
    Truncation GA: 100 per epoch -> keep top 10% (10 elites), kill bottom 90%,
    breed 90 children via uniform nibble crossover + per-bit XOR mutation.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    pop = rng.integers(0, 2, size=(POP, N_BITS), dtype=np.uint8)
    scores = np.array([eval_bits(pop[k]) for k in range(POP)])
    evals = POP

    order = np.argsort(scores)
    pop, scores = pop[order], scores[order]
    best_c, best_bits = float(scores[0]), pop[0].copy()

    curve = np.empty(ITERS)
    curve[0] = best_c

    if verbose:
        print(f"\n=== GA EPOCH-BY-EPOCH TRACE (seed={seed}, pop={POP}, kill=90%, p_mut={p_mut}) ===")
        print(f"{'Ep':>3} {'Evals':>5} | {'Best RM':>12} {'Top10 Mean':>12} | "
              f"{'Fuel':>8} {'Maint':>8} {'Lab':>6} {'SU':>5} | {'UpH':>3} {'Waste':>5} {'Def':>4} | Best b1..b10")
        print("-" * 145)

    def log_epoch(ep_num):
        _, m = eval_schedule(decode_40bits(best_bits), full_report=True)
        print(f"{ep_num:3d} {evals:5d} | {best_c:12,.1f} {scores[:KEEP_TOP].mean():12,.1f} | "
              f"{m['fuel']:8,.0f} {m['maint']:8,.0f} {m['lab']:6,.0f} {m['su']:5,.0f} | "
              f"{m['up_hrs']:3d} {m['waste_mwh']:5,.0f} {m['unmet_mw']+m['res_def_mw']:4.0f} | {fmt_b(m['b_vec'])}")

    if verbose:
        log_epoch(1)

    for ep in range(1, ITERS):
        elites = pop[:KEEP_TOP]                     # survive: top 10%
        nxt = np.empty((POP, N_BITS), dtype=np.uint8)
        nxt_scores = np.empty(POP, dtype=np.float64)

        # Generate POP new candidates (strictly POP evals/epoch -> exact BUDGET parity)
        for k in range(POP):
            p1 = elites[int(rng.integers(0, KEEP_TOP))]
            p2 = elites[int(rng.integers(0, KEEP_TOP))]
            # Uniform crossover per 4-bit generator block (allows 2-unit swaps cleanly)
            mask = np.repeat(rng.random(N_GEN) < 0.5, BITS_PER_GEN)
            child = np.where(mask, p1, p2).astype(np.uint8)
            # Bit-flip mutation
            child ^= (rng.random(N_BITS) < p_mut).astype(np.uint8)
            nxt[k] = child
            nxt_scores[k] = eval_bits(child)
            evals += 1

        # Pool old elites + new children, keep top POP (strictly preserves top 10% without extra evals)
        all_pop = np.vstack([elites, nxt])
        all_sc = np.concatenate([scores[:KEEP_TOP], nxt_scores])
        keep = np.argsort(all_sc)[:POP]
        pop, scores = all_pop[keep], all_sc[keep]

        if scores[0] < best_c:
            best_c, best_bits = float(scores[0]), pop[0].copy()
        curve[ep] = best_c

        if verbose:
            log_epoch(ep + 1)

    assert evals == BUDGET
    return best_c, time.perf_counter() - t0, curve, best_bits


def run_aco(seed, rho=0.20, q_scale=5e5, verbose=True):
    """
    Bit-Slot ACO: 40 pairs of bit weights tau[40, 2] -> sample 100 ants/epoch ->
    evaporate by (1 - rho) -> top 10% (10 best ants) deposit Q / (J + 1).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    tau = np.ones((N_BITS, 2), dtype=np.float64)
    best_c, best_bits = np.inf, None
    curve = np.empty(ITERS)
    evals = 0

    if verbose:
        print(f"\n=== ACO EPOCH-BY-EPOCH TRACE (seed={seed}, ants={POP}, top={KEEP_TOP}, rho={rho}) ===")
        print(f"{'Ep':>3} {'Evals':>5} | {'Best RM':>12} {'Top10 Mean':>12} | "
              f"{'Fuel':>8} {'Maint':>8} {'Lab':>6} {'SU':>5} | {'UpH':>3} {'Waste':>5} {'Def':>4} {'Conf%':>5} | Best b1..b10")
        print("-" * 151)

    for ep in range(ITERS):
        ants = np.empty((POP, N_BITS), dtype=np.uint8)
        costs = np.empty(POP, dtype=np.float64)
        p1 = tau[:, 1] / (tau[:, 0] + tau[:, 1])

        for k in range(POP):
            bits = (rng.random(N_BITS) < p1).astype(np.uint8)
            c = eval_bits(bits)
            evals += 1
            ants[k], costs[k] = bits, c
            if c < best_c:
                best_c, best_bits = c, bits.copy()

        curve[ep] = best_c

        # Evaporate all 40x2 weights
        tau *= (1.0 - rho)

        # Deposit Q / (J + 1) on chosen bits of top 10% ants (matched pressure to GA!)
        winners = np.argsort(costs)[:KEEP_TOP]
        for idx in winners:
            dep = q_scale / (costs[idx] + 1.0)
            for i in range(N_BITS):
                tau[i, ants[idx, i]] += dep

        np.clip(tau, 0.05, 10.0, out=tau)

        if verbose:
            _, m = eval_schedule(decode_40bits(best_bits), full_report=True)
            conf = 100.0 * float(np.mean(np.maximum(p1, 1.0 - p1)))
            print(f"{ep+1:3d} {evals:5d} | {best_c:12,.1f} {costs[winners].mean():12,.1f} | "
                  f"{m['fuel']:8,.0f} {m['maint']:8,.0f} {m['lab']:6,.0f} {m['su']:5,.0f} | "
                  f"{m['up_hrs']:3d} {m['waste_mwh']:5,.0f} {m['unmet_mw']+m['res_def_mw']:4.0f} {conf:5.1f} | {fmt_b(m['b_vec'])}")

    assert evals == BUDGET
    return best_c, time.perf_counter() - t0, curve, best_bits


# =============================================================================
# 4. RUN LIVE SINGLE-SEED TRACE (SEED 0) + QUICK SUMMARY
# =============================================================================
if __name__ == "__main__":
    # Reference baselines
    always_on_c, always_on_m = eval_schedule(np.zeros(N_GEN), full_report=True)
    rand_r = run_random(0)
    ga_r   = run_ga(0, p_mut=0.05, verbose=True)
    aco_r  = run_aco(0, rho=0.20,  verbose=True)

    print("\n" + "=" * 112)
    print(f"SEED-0 FINAL COMPARISON (Budget = {POP} x {ITERS} = {BUDGET} evals)")
    print("=" * 112)
    print(f"{'Method':<16} | {'Fuel(RM)':>9} {'Maint(RM)':>9} {'Lab(RM)':>8} {'SU(RM)':>6} | "
          f"{'UpHrs':>5} {'Waste':>6} {'DefMW':>5} | {'Total RM':>12} {'Time(s)':>7}")
    print("-" * 112)

    rows = [
        ("All Always ON", always_on_m, 0.0),
        ("Random 40-bit", eval_schedule(decode_40bits(rand_r[3]), True)[1], rand_r[1]),
        ("GA (top 10%)",  eval_schedule(decode_40bits(ga_r[3]),   True)[1], ga_r[1]),
        ("ACO (top 10%)", eval_schedule(decode_40bits(aco_r[3]),  True)[1], aco_r[1]),
    ]
    for label, m, tm in rows:
        print(f"{label:<16} | {m['fuel']:9,.0f} {m['maint']:9,.0f} {m['lab']:8,.0f} {m['su']:6,.0f} | "
              f"{m['up_hrs']:5d} {m['waste_mwh']:6,.0f} {m['unmet_mw']+m['res_def_mw']:5.0f} | "
              f"{m['total']:12,.2f} {tm:7.3f}")

    print("\nLearned Uptime Hours (G1..G10):")
    for label, r in [("GA ", ga_r), ("ACO", aco_r)]:
        _, m = eval_schedule(decode_40bits(r[3]), True)
        hrs_str = ", ".join(f"G{i+1}:{m['uptime_vec'][i]:2d}h" for i in range(N_GEN))
        print(f"  {label} -> {hrs_str}")