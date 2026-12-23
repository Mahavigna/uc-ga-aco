import time
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. SYSTEM CONFIGURATION (4-Zone Peninsular Malaysia Model, 12 Units, 24 Hours)
# =============================================================================
HOURS = 24
N_ZONES = 4
N_GEN = 12
N_BITS = 20

# Strict shared evaluation budget for Random, GA, and ACO
POP = 25
ITERS = 80
BUDGET = POP * ITERS          # 2,000 evaluations (0.19% of 2^20 = 1,048,576 states)
SEEDS = np.arange(20)         # 20 independent seeds: 0..19

ZONE_NAMES = ("Z0 North (Perai)", "Z1 Central (KV)", "Z2 East (Kenyir)", "Z3 South (Johor)")

# Generator columns:
# [0]zone, [1]must_run(1/0), [2]P_min, [3]P_max, [4]R_max(MW/h),
# [5]a(RM/h), [6]b(RM/MWh), [7]c(RM/MW^2h), [8]SU(RM),
# [9]MUT(h), [10]MDT(h), [11]init_streak(h), [12]init_P(MW), [13]r_target
GEN_NAMES = (
    "G0  Z0 Perai CCGT-1 (MR)",
    "G1  Z0 Perai CCGT-2 (MR)",
    "G2  Z0 North OCGT",
    "G3  Z1 Central Coal (MR)",
    "G4  Z1 Central CCGT",
    "G5  Z1 Central OCGT",
    "G6  Z2 Kenyir Hydro-A",
    "G7  Z2 Kenyir Hydro-B",
    "G8  Z2 Kenyir Hybrid",
    "G9  Z3 South CCGT-1 (MR)",
    "G10 Z3 South CCGT-2",
    "G11 Z3 South OCGT",
)

GENS = np.array([
    # z, MR, Pmin, Pmax, Rmax,    a,     b,      c,      SU, MUT, MDT, st0,   P0, r_tgt
    [0,  1,  240,  536,  180, 1200, 145.0, 0.012,      0.0,   1,   1,   8, 460.0, 1.00],
    [0,  1,  240,  535,  180, 1250, 148.0, 0.012,      0.0,   1,   1,   8, 440.0, 1.00],
    [0,  0,   40,  220,  220,  600, 255.0, 0.040,  14000.0,   2,   2,  -2,   0.0, 0.30],
    [1,  1,  250,  600,  120, 1500, 122.0, 0.010,      0.0,   1,   1,   8, 580.0, 1.00],
    [1,  0,  100,  350,  180,  900, 178.0, 0.020,  26000.0,   4,   4,  -4,   0.0, 0.70],
    [1,  0,   40,  260,  260,  700, 285.0, 0.050,  11000.0,   1,   1,  -1,   0.0, 0.25],
    [2,  0,   30,  200,  200,  150,  28.0, 0.005,   2500.0,   2,   2,   2, 180.0, 0.50],
    [2,  0,   30,  200,  200,  160,  32.0, 0.005,   2500.0,   2,   2,  -2,   0.0, 0.50],
    [2,  0,   20,  180,  180,  200,  95.0, 0.015,   1800.0,   1,   1,  -1,   0.0, 0.40],
    [3,  1,  220,  520,  150, 1300, 138.0, 0.011,      0.0,   1,   1,   8, 500.0, 1.00],
    [3,  0,   80,  320,  160,  850, 172.0, 0.022,  22000.0,   4,   4,  -4,   0.0, 0.65],
    [3,  0,   30,  220,  220,  620, 262.0, 0.045,  12000.0,   2,   2,  -2,   0.0, 0.25],
], dtype=np.float64)

# Flat Python tuples for fast inner-loop indexing
G_ZONE   = tuple(int(x) for x in GENS[:, 0])
IS_MR    = tuple(int(x) for x in GENS[:, 1])
P_MIN    = tuple(GENS[:, 2])
P_MAX    = tuple(GENS[:, 3])
R_MAX    = tuple(GENS[:, 4])
A        = tuple(GENS[:, 5])
B        = tuple(GENS[:, 6])
C        = tuple(GENS[:, 7])
SU       = tuple(GENS[:, 8])
MIN_UP   = tuple(int(x) for x in GENS[:, 9])
MIN_DN   = tuple(int(x) for x in GENS[:, 10])
INIT_ST  = tuple(int(x) for x in GENS[:, 11])
INIT_U   = tuple(1 if s > 0 else 0 for s in INIT_ST)
INIT_P   = tuple(GENS[:, 12])
R_TARGET = tuple(GENS[:, 13])

# Normalize b_g and SU_g to [0, 1] across dispatchable (flexible) units
flex_idx = [g for g in range(N_GEN) if IS_MR[g] == 0]
b_flex = np.array([B[g] for g in flex_idx])
su_flex = np.array([SU[g] for g in flex_idx])
B_HAT = tuple(
    0.0 if IS_MR[g] == 1 else float((B[g] - b_flex.min()) / (b_flex.max() - b_flex.min()))
    for g in range(N_GEN)
)
SU_HAT = tuple(
    0.0 if IS_MR[g] == 1 else float((SU[g] - su_flex.min()) / (su_flex.max() - su_flex.min()))
    for g in range(N_GEN)
)

# Tie-line corridors: (u_zone, v_zone, F_max_MW, loss_fraction, label)
TIE_LINES = (
    (0, 1, 360.0, 0.025, "E0 North-Central"),
    (2, 1, 260.0, 0.030, "E1 East-Central"),
    (3, 1, 340.0, 0.020, "E2 South-Central"),
    (0, 2, 220.0, 0.035, "E3 North-East"),
    (2, 3, 220.0, 0.030, "E4 East-South"),
)
N_EDGES = len(TIE_LINES)
F_MAX = tuple(e[2] for e in TIE_LINES)
LOSS  = tuple(e[3] for e in TIE_LINES)

INCIDENT_EDGES = tuple(
    tuple(e for e, (u, v, _, _, _) in enumerate(TIE_LINES) if u == z or v == z)
    for z in range(N_ZONES)
)

# 24-hour Peninsular Malaysia load profile (MW per zone)
LOAD_MULT = np.array([
    0.66, 0.62, 0.59, 0.58, 0.59, 0.63, 0.70, 0.80,
    0.89, 0.94, 0.97, 0.98, 0.94, 0.98, 1.00, 0.99,
    0.95, 0.89, 0.87, 0.91, 0.88, 0.82, 0.75, 0.69,
], dtype=np.float64)
PEAK_Z = np.array([770.0, 1610.0, 385.0, 735.0], dtype=np.float64)  # sum = 3,500 MW
DEMAND_Z = np.round(np.outer(LOAD_MULT, PEAK_Z), 1)
DEMAND_Z_TUP = tuple(tuple(row) for row in DEMAND_Z)
DEMAND_TOT = tuple(float(row.sum()) for row in DEMAND_Z)

# Penalty weights (scaled to ~RM 9.5M daily operating cost)
W_SW    = 8000.0      # RM per ON/OFF transition
W_DUTY  = 300000.0    # RM per unit squared duty-cycle error
W_UNMET = 25000.0     # RM/MW unmet zonal load (VoLL)
W_RES   = 5000.0      # RM/MW spinning reserve deficit
W_SPILL = 10000.0     # RM/MW unexportable minimum-output surplus

NIBBLE_W = np.array([8.0, 4.0, 2.0, 1.0], dtype=np.float64)


# =============================================================================
# 2. PRECOMPUTE ALL LOSSY SIMPLE PATHS & SORTED ZONAL DISPATCH ROUTES
# =============================================================================
def build_path_tables():
    """Precompute all simple directed paths (src->dst) with exact loss multipliers."""
    adj = [[] for _ in range(N_ZONES)]
    for e, (u, v, _, _, _) in enumerate(TIE_LINES):
        adj[u].append((v, e, 0))  # dir=0: u -> v
        adj[v].append((u, e, 1))  # dir=1: v -> u

    def dfs(cur, dst, visited, path_edges, path_dirs, out):
        if cur == dst:
            # Backward pass: MW entering edge k per 1 MW delivered at dst
            L = len(path_edges)
            edge_mults = [0.0] * L
            mult = 1.0
            for k in range(L - 1, -1, -1):
                mult /= (1.0 - LOSS[path_edges[k]])
                edge_mults[k] = mult
            out.append((tuple(path_edges), tuple(path_dirs), tuple(edge_mults), mult))
            return
        for nxt, e, d in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                path_edges.append(e)
                path_dirs.append(d)
                dfs(nxt, dst, visited, path_edges, path_dirs, out)
                path_edges.pop()
                path_dirs.pop()
                visited.remove(nxt)

    # Surplus export routes: (src, dst, edges, dirs, edge_mults, src_mult) sorted by loss
    surplus_routes = []
    # Dispatch routes: (eff_cost, g, dst, edges, dirs, edge_mults, gen_mult)
    dispatch_routes = []

    for src in range(N_ZONES):
        for dst in range(N_ZONES):
            paths = []
            dfs(src, dst, {src}, [], [], paths)
            paths.sort(key=lambda item: item[3])  # ascending gen_mult = lowest loss first
            if src != dst:
                for edges, dirs, edge_mults, src_mult in paths:
                    surplus_routes.append((src, dst, edges, dirs, edge_mults, src_mult))
            for g in range(N_GEN):
                if G_ZONE[g] == src:
                    for edges, dirs, edge_mults, gen_mult in paths:
                        eff_cost = B[g] * gen_mult  # RM per delivered MWh at dst
                        dispatch_routes.append(
                            (eff_cost, g, dst, edges, dirs, edge_mults, gen_mult)
                        )

    surplus_routes.sort(key=lambda r: r[5])
    dispatch_routes.sort(key=lambda r: r[0])
    return tuple(surplus_routes), tuple(dispatch_routes)


SURPLUS_ROUTES, DISPATCH_ROUTES = build_path_tables()


# =============================================================================
# 3. 20-BIT DECODER & DETERMINISTIC 4-ZONE 24-HOUR SIMULATOR
# =============================================================================
def decode_bits(bits):
    """Decode length-20 binary array into 5 normalized weights theta in [0, 1]^5."""
    nibbles = bits.reshape(5, 4)          # 5 slices of 4 bits: (b3, b2, b1, b0)
    unsigned_vals = nibbles @ NIBBLE_W    # 8*b3 + 4*b2 + 2*b1 + 1*b0 in 0..15
    return unsigned_vals / 15.0


def simulate_uc(theta, w_sw=W_SW, w_duty=W_DUTY, record_trace=False):
    """
    Deterministic 24-hour 4-zone UC + ramp- & tie-line-constrained dispatch.
    Returns scalar J(theta), or (J(theta), info_dict) if record_trace=True.
    """
    th1, th2, th3, th4, th5 = (
        float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
    )

    u_prev = list(INIT_U)
    p_prev = list(INIT_P)
    streak = list(INIT_ST)
    on_hours = [0] * N_GEN
    sw_count = [0] * N_GEN
    cong_prev = [0.0] * N_ZONES

    fuel_cost = 0.0
    startup_cost = 0.0
    unmet_pen = 0.0
    res_pen = 0.0
    spill_pen = 0.0

    if record_trace:
        u_mat = np.zeros((HOURS, N_GEN), dtype=np.int8)
        p_mat = np.zeros((HOURS, N_GEN), dtype=np.float64)
        f_net_mat = np.zeros((HOURS, N_EDGES), dtype=np.float64)
        cong_mat = np.zeros((HOURS, N_ZONES), dtype=np.float64)
        unmet_mw_total = 0.0
        res_def_total = 0.0

    for t in range(HOURS):
        dz = DEMAND_Z_TUP[t]
        req_sys = 1.10 * DEMAND_TOT[t]
        inv_t = (1.0 / t) if t > 0 else 0.0

        u_cur = [0] * N_GEN
        l_bnd = [0.0] * N_GEN
        u_bnd = [0.0] * N_GEN
        cap_on = 0.0
        free_scored = []

        # Step 1: Must-run & MUT/MDT locks; priority-score unlocked flexible units
        for g in range(N_GEN):
            up = u_prev[g]
            st = streak[g]
            # Ramp-feasible bounds if unit g is ON at hour t
            if up == 1:
                lg = P_MIN[g] if (p_prev[g] - R_MAX[g]) < P_MIN[g] else (p_prev[g] - R_MAX[g])
                ug_hi = P_MAX[g] if (p_prev[g] + R_MAX[g]) > P_MAX[g] else (p_prev[g] + R_MAX[g])
            else:
                lg = P_MIN[g]
                ug_hi = P_MAX[g] if (P_MIN[g] + R_MAX[g]) > P_MAX[g] else (P_MIN[g] + R_MAX[g])

            if IS_MR[g] == 1 or (up == 1 and st < MIN_UP[g]):
                u_cur[g] = 1
                l_bnd[g] = lg
                u_bnd[g] = ug_hi
                cap_on += ug_hi
            elif up == 0 and (-st) < MIN_DN[g]:
                u_cur[g] = 0
            else:
                r_prev = on_hours[g] * inv_t
                sc = (
                    th1 * B_HAT[g]
                    + th2 * SU_HAT[g] * (1 - up)
                    - th3 * up
                    + th4 * (r_prev - R_TARGET[g])
                    + th5 * cong_prev[G_ZONE[g]]
                )
                free_scored.append((sc, g, lg, ug_hi))

        # Step 2: Commit unlocked flexible units in ascending score order for 10% reserve
        if cap_on < req_sys:
            free_scored.sort()  # ascending score; deterministic tie-break by g
            for _, g, lg, ug_hi in free_scored:
                u_cur[g] = 1
                l_bnd[g] = lg
                u_bnd[g] = ug_hi
                cap_on += ug_hi
                if cap_on >= req_sys:
                    break

        if cap_on < req_sys:
            deficit_r = req_sys - cap_on
            res_pen += W_RES * deficit_r
            if record_trace:
                res_def_total += deficit_r

        # Step 3: Zonal Dispatch with Ramp Limits, Tie-Line Caps, and Losses
        p_cur = [0.0] * N_GEN
        headroom = [0.0] * N_GEN
        bal = [-dz[0], -dz[1], -dz[2], -dz[3]]

        for g in range(N_GEN):
            if u_cur[g] == 1:
                p_cur[g] = l_bnd[g]
                headroom[g] = u_bnd[g] - l_bnd[g]
                bal[G_ZONE[g]] += l_bnd[g]

        # Directed edge flows: f_fwd[e] (u->v >= 0), f_rev[e] (v->u >= 0)
        f_fwd = [0.0] * N_EDGES
        f_rev = [0.0] * N_EDGES

        # Phase 3a: Export any mandatory P_min surplus (bal[src] > 0) via lowest-loss paths
        if bal[0] > 1e-9 or bal[1] > 1e-9 or bal[2] > 1e-9 or bal[3] > 1e-9:
            for src, dst, edges, dirs, edge_mults, src_mult in SURPLUS_ROUTES:
                if bal[src] <= 1e-9 or bal[dst] >= -1e-9:
                    continue
                x = -bal[dst]
                max_s = bal[src] / src_mult
                if max_s < x:
                    x = max_s
                for k in range(len(edges)):
                    e = edges[k]
                    cap_rem = F_MAX[e] - (f_fwd[e] + f_rev[e])
                    max_e = cap_rem / edge_mults[k]
                    if max_e < x:
                        x = max_e
                if x > 1e-9:
                    bal[src] -= x * src_mult
                    bal[dst] += x
                    for k in range(len(edges)):
                        e = edges[k]
                        fl = x * edge_mults[k]
                        if dirs[k] == 0:
                            f_fwd[e] += fl
                        else:
                            f_rev[e] += fl

        # Phase 3b: Serve remaining zonal deficits by ascending delivered marginal cost
        for _, g, dst, edges, dirs, edge_mults, gen_mult in DISPATCH_ROUTES:
            if bal[dst] >= -1e-9 or headroom[g] <= 1e-9:
                continue
            x = -bal[dst]
            max_g = headroom[g] / gen_mult
            if max_g < x:
                x = max_g
            for k in range(len(edges)):
                e = edges[k]
                cap_rem = F_MAX[e] - (f_fwd[e] + f_rev[e])
                max_e = cap_rem / edge_mults[k]
                if max_e < x:
                    x = max_e
            if x > 1e-9:
                dp = x * gen_mult
                p_cur[g] += dp
                headroom[g] -= dp
                bal[dst] += x
                for k in range(len(edges)):
                    e = edges[k]
                    fl = x * edge_mults[k]
                    if dirs[k] == 0:
                        f_fwd[e] += fl
                    else:
                        f_rev[e] += fl

        # Penalize any unmet zonal demand or unexportable minimum-output spill
        for z in range(N_ZONES):
            if bal[z] < -1e-6:
                unmet_pen += W_UNMET * (-bal[z])
                if record_trace:
                    unmet_mw_total += -bal[z]
            elif bal[z] > 1e-6:
                spill_pen += W_SPILL * bal[z]

        # Step 4: Compute tie-line utilization & zonal congestion for hour t+1
        util = [abs(f_fwd[e] - f_rev[e]) / F_MAX[e] for e in range(N_EDGES)]
        cong_cur = [max(util[e] for e in INCIDENT_EDGES[z]) for z in range(N_ZONES)]
        cong_prev = cong_cur

        # Step 5: Accumulate monetary costs, switch counts, streaks, and previous outputs
        for g in range(N_GEN):
            ug = u_cur[g]
            up = u_prev[g]
            if ug == 1:
                pg = p_cur[g]
                fuel_cost += A[g] + B[g] * pg + C[g] * pg * pg
                on_hours[g] += 1
                if up == 0:
                    startup_cost += SU[g]
            if ug != up:
                sw_count[g] += 1
                streak[g] = 1 if ug == 1 else -1
            else:
                streak[g] = (streak[g] + 1) if ug == 1 else (streak[g] - 1)
            u_prev[g] = ug
            p_prev[g] = p_cur[g]

        if record_trace:
            u_mat[t] = u_cur
            p_mat[t] = p_cur
            f_net_mat[t] = [f_fwd[e] - f_rev[e] for e in range(N_EDGES)]
            cong_mat[t] = cong_cur

    total_switches = sum(sw_count)
    r_final = [on_hours[g] / float(HOURS) for g in range(N_GEN)]
    duty_sq_err = sum((r_final[g] - R_TARGET[g]) ** 2 for g in range(N_GEN))

    sw_pen = w_sw * total_switches
    duty_pen = w_duty * duty_sq_err
    viol_pen = unmet_pen + res_pen + spill_pen
    total_cost = fuel_cost + startup_cost + sw_pen + duty_pen + viol_pen

    if not record_trace:
        return total_cost

    return total_cost, {
        "total": total_cost,
        "fuel": fuel_cost,
        "startup": startup_cost,
        "monetary": fuel_cost + startup_cost,
        "switches": total_switches,
        "sw_pen": sw_pen,
        "duty_sq_err": duty_sq_err,
        "duty_pen": duty_pen,
        "viol_pen": viol_pen,
        "unmet_mw": unmet_mw_total,
        "res_def_mw": res_def_total,
        "r_final": np.array(r_final),
        "u_mat": u_mat,
        "p_mat": p_mat,
        "f_net_mat": f_net_mat,
        "cong_mat": cong_mat,
    }


def eval_bits(bits, w_sw=W_SW, w_duty=W_DUTY):
    return simulate_uc(decode_bits(bits), w_sw=w_sw, w_duty=w_duty, record_trace=False)


# =============================================================================
# 4. OPTIMIZERS (EXACT SAME BUDGET = POP * ITERS EVALUATIONS)
# =============================================================================
def run_random(seed, w_sw=W_SW, w_duty=W_DUTY):
    """Baseline: uniform random 20-bit search."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    best_cost = np.inf
    best_bits = None
    curve = np.empty(ITERS, dtype=np.float64)
    eval_count = 0

    for it in range(ITERS):
        for _ in range(POP):
            bits = rng.integers(0, 2, size=N_BITS, dtype=np.uint8)
            c = eval_bits(bits, w_sw, w_duty)
            eval_count += 1
            if c < best_cost:
                best_cost = c
                best_bits = bits.copy()
        curve[it] = best_cost

    assert eval_count == BUDGET
    return best_cost, time.perf_counter() - t0, curve, best_bits


def run_ga(seed, p_mut=0.05, p_cross=0.85, tourney_k=2, w_sw=W_SW, w_duty=W_DUTY):
    """
    Flat Binary GA on 20-bit string:
    Tournament selection + single-point crossover at bit m + bit-flip mutation + elitism.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    pop = rng.integers(0, 2, size=(POP, N_BITS), dtype=np.uint8)
    scores = np.empty(POP, dtype=np.float64)
    eval_count = 0

    for k in range(POP):
        scores[k] = eval_bits(pop[k], w_sw, w_duty)
        eval_count += 1

    best_idx = int(np.argmin(scores))
    best_cost = float(scores[best_idx])
    best_bits = pop[best_idx].copy()

    curve = np.empty(ITERS, dtype=np.float64)
    curve[0] = best_cost

    for it in range(1, ITERS):
        nxt = np.empty_like(pop)
        nxt_scores = np.empty(POP, dtype=np.float64)

        for k in range(POP):
            i1 = rng.integers(0, POP, size=tourney_k)
            p1 = pop[i1[int(np.argmin(scores[i1]))]]
            i2 = rng.integers(0, POP, size=tourney_k)
            p2 = pop[i2[int(np.argmin(scores[i2]))]]

            # Single-point crossover at bit m in 1..19 (m bits from p1, 20-m from p2)
            if rng.random() < p_cross:
                m = int(rng.integers(1, N_BITS))
                child = np.empty(N_BITS, dtype=np.uint8)
                child[:m] = p1[:m]
                child[m:] = p2[m:]
            else:
                child = p1.copy()

            # Per-bit XOR mutation
            child ^= (rng.random(N_BITS) < p_mut).astype(np.uint8)

            nxt[k] = child
            nxt_scores[k] = eval_bits(child, w_sw, w_duty)
            eval_count += 1

        gen_best = int(np.argmin(nxt_scores))
        if nxt_scores[gen_best] < best_cost:
            best_cost = float(nxt_scores[gen_best])
            best_bits = nxt[gen_best].copy()

        # Elitism with zero extra fitness evaluations
        worst_idx = int(np.argmax(nxt_scores))
        if nxt_scores[worst_idx] > best_cost:
            nxt[worst_idx] = best_bits.copy()
            nxt_scores[worst_idx] = best_cost

        pop = nxt
        scores = nxt_scores
        curve[it] = best_cost

    assert eval_count == BUDGET
    return best_cost, time.perf_counter() - t0, curve, best_bits


def run_aco(seed, rho=0.20, q_scale=3.0e6, top_k=3, tau_min=0.05, tau_max=10.0,
            w_sw=W_SW, w_duty=W_DUTY):
    """
    Flat Bit-Slot ACO on 20-bit string:
    tau[20, 2] stores (weight_0, weight_1) per bit slot -> sample 20 bits ->
    evaporate by (1 - rho) -> deposit Q / (J(theta) + 1) on top_k ants' chosen bits.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    tau = np.ones((N_BITS, 2), dtype=np.float64)
    best_cost = np.inf
    best_bits = None
    curve = np.empty(ITERS, dtype=np.float64)
    eval_count = 0

    for it in range(ITERS):
        ants = np.empty((POP, N_BITS), dtype=np.uint8)
        costs = np.empty(POP, dtype=np.float64)
        p1 = tau[:, 1] / (tau[:, 0] + tau[:, 1])

        for k in range(POP):
            bits = (rng.random(N_BITS) < p1).astype(np.uint8)
            c = eval_bits(bits, w_sw, w_duty)
            eval_count += 1
            ants[k] = bits
            costs[k] = c
            if c < best_cost:
                best_cost = c
                best_bits = bits.copy()

        curve[it] = best_cost

        # Evaporate all 20x2 bit weights by (1 - rho)
        tau *= (1.0 - rho)

        # Elitist top_k deposit: Q / (J(theta) + 1) on chosen bits
        winners = np.argsort(costs)[:top_k]
        for idx in winners:
            dep = q_scale / (costs[idx] + 1.0)
            chosen = ants[idx]
            for i in range(N_BITS):
                tau[i, chosen[i]] += dep

        np.clip(tau, tau_min, tau_max, out=tau)

    assert eval_count == BUDGET
    return best_cost, time.perf_counter() - t0, curve, best_bits


# =============================================================================
# 5. AUDIT HELPER & MAIN EXPERIMENTAL RUNNER
# =============================================================================
def bits_to_str(bits):
    s = "".join(str(int(b)) for b in bits)
    return " ".join(s[k:k + 4] for k in range(0, N_BITS, 4))


def audit_schedule(info):
    """Independent physical verification of ramp, must-run, tie-line, and balance constraints."""
    u_mat, p_mat, f_mat = info["u_mat"], info["p_mat"], info["f_net_mat"]

    # 1. Must-run check
    mr_ok = all(int(u_mat[:, g].sum()) == HOURS for g in range(N_GEN) if IS_MR[g] == 1)

    # 2. Ramp check for continuing online hours
    max_ramp_viol = 0.0
    for g in range(N_GEN):
        prev_u, prev_p = INIT_U[g], INIT_P[g]
        for t in range(HOURS):
            if u_mat[t, g] == 1 and prev_u == 1:
                viol = abs(p_mat[t, g] - prev_p) - R_MAX[g]
                if viol > max_ramp_viol:
                    max_ramp_viol = viol
            prev_u, prev_p = int(u_mat[t, g]), float(p_mat[t, g])

    # 3. Tie-line thermal limit check
    max_line_util = float(np.max(np.abs(f_mat) / np.array(F_MAX)))

    # 4. Zonal power balance check with losses
    max_zonal_err = 0.0
    for t in range(HOURS):
        z_gen = [0.0] * N_ZONES
        for g in range(N_GEN):
            z_gen[G_ZONE[g]] += p_mat[t, g]
        for e, (u, v, _, loss_e, _) in enumerate(TIE_LINES):
            fl = f_mat[t, e]
            if fl >= 0.0:
                z_gen[u] -= fl
                z_gen[v] += (1.0 - loss_e) * fl
            else:
                z_gen[v] -= (-fl)
                z_gen[u] += (1.0 - loss_e) * (-fl)
        for z in range(N_ZONES):
            err = abs(z_gen[z] - DEMAND_Z[t, z])
            if err > max_zonal_err:
                max_zonal_err = err

    return mr_ok, max_ramp_viol, max_line_util, max_zonal_err


if __name__ == "__main__":
    # --- Baseline 1: Fixed Default theta = (0.5, 0.5, 0.5, 0.5, 0.5) ---
    def_theta = np.full(5, 0.5, dtype=np.float64)
    def_cost, def_info = simulate_uc(def_theta, W_SW, W_DUTY, record_trace=True)

    # --- Main 20-Seed Benchmark (Budget = 2,000 evaluations each) ---
    res = {
        "Random": [run_random(int(s)) for s in SEEDS],
        "GA":     [run_ga(int(s), p_mut=0.05, p_cross=0.85) for s in SEEDS],
        "ACO":    [run_aco(int(s), rho=0.20, q_scale=3.0e6, top_k=3) for s in SEEDS],
    }

    print("=" * 84)
    print(f"PENINSULAR MALAYSIA 4-ZONE UC BENCHMARK | Budget={BUDGET} evals | {len(SEEDS)} seeds")
    print(f"Penalties: w_sw={W_SW:,.0f} RM/switch, w_duty={W_DUTY:,.0f} RM")
    print("=" * 84)
    print(f"{'Method':<14} {'Best (RM)':>14} {'Mean (RM)':>14} {'Std (RM)':>12} {'Time (s)':>10}")
    print(f"{'Fixed(0.5)':<14} {def_cost:14,.1f} {def_cost:14,.1f} {0.0:12,.1f} {'-':>10}")
    for name, runs in res.items():
        c = np.array([r[0] for r in runs])
        tm = float(np.mean([r[1] for r in runs]))
        print(f"{name:<14} {c.min():14,.1f} {c.mean():14,.1f} {c.std(ddof=1):12,.1f} {tm:10.4f}")

    print("\n--- BEST SCHEDULE COST BREAKDOWN ---")
    for name in ("Random", "GA", "ACO"):
        best_r = min(res[name], key=lambda r: r[0])
        th = decode_bits(best_r[3])
        _, inf = simulate_uc(th, W_SW, W_DUTY, record_trace=True)
        print(
            f"{name:<6} | bits={bits_to_str(best_r[3])} | "
            f"theta=({th[0]:.2f},{th[1]:.2f},{th[2]:.2f},{th[3]:.2f},{th[4]:.2f})\n"
            f"       | J=RM {inf['total']:,.1f} | Fuel+SU=RM {inf['monetary']:,.1f} | "
            f"Sw={inf['switches']} (RM {inf['sw_pen']:,.0f}) | "
            f"DutyErr={inf['duty_sq_err']:.4f} (RM {inf['duty_pen']:,.0f}) | "
            f"Viol=RM {inf['viol_pen']:,.0f} (Unmet={inf['unmet_mw']:.1f} MW)"
        )

    # Physical constraint audit on overall best solution
    overall_best = min(res["GA"] + res["ACO"], key=lambda r: r[0])
    best_th = decode_bits(overall_best[3])
    _, best_info = simulate_uc(best_th, W_SW, W_DUTY, record_trace=True)
    mr_ok, ramp_v, line_u, z_err = audit_schedule(best_info)
    print(
        f"\n--- PHYSICAL AUDIT (OVERALL BEST) ---\n"
        f"Must-run locked 24h: {mr_ok} | Max ramp violation: {ramp_v:.6f} MW | "
        f"Peak tie-line util: {line_u*100:.1f}% | Max zonal balance error: {z_err:.6f} MW"
    )

    # --- Parameter Study (Same Budget = 2,000 evals, 20 seeds each) ---
    ga_pmuts = [0.01, 0.05, 0.15]
    aco_rhos = [0.05, 0.20, 0.50]

    ga_mid = np.array([r[0] for r in res["GA"]])
    aco_mid = np.array([r[0] for r in res["ACO"]])

    ga_lo = np.array([run_ga(int(s), p_mut=ga_pmuts[0])[0] for s in SEEDS])
    ga_hi = np.array([run_ga(int(s), p_mut=ga_pmuts[2])[0] for s in SEEDS])
    aco_lo = np.array([run_aco(int(s), rho=aco_rhos[0])[0] for s in SEEDS])
    aco_hi = np.array([run_aco(int(s), rho=aco_rhos[2])[0] for s in SEEDS])

    ga_mu  = [ga_lo.mean(),  ga_mid.mean(),  ga_hi.mean()]
    ga_sd  = [ga_lo.std(ddof=1), ga_mid.std(ddof=1), ga_hi.std(ddof=1)]
    aco_mu = [aco_lo.mean(), aco_mid.mean(), aco_hi.mean()]
    aco_sd = [aco_lo.std(ddof=1), aco_mid.std(ddof=1), aco_hi.std(ddof=1)]

    print("\n--- PARAMETER STUDY (20 Seeds, Budget = 2,000 evals) ---")
    for pm, mu, sd in zip(ga_pmuts, ga_mu, ga_sd):
        print(f"GA  p_mut={pm:<5.2f} -> Mean=RM {mu:12,.1f} | Std=RM {sd:9,.1f}")
    for rh, mu, sd in zip(aco_rhos, aco_mu, aco_sd):
        print(f"ACO rho  ={rh:<5.2f} -> Mean=RM {mu:12,.1f} | Std=RM {sd:9,.1f}")

    # --- Penalty-Weight Sensitivity Study (5 seeds per regime) ---
    regimes = [
        ("Pure Economic",       0.0,       0.0),
        ("Balanced (Main)",  8000.0,  300000.0),
        ("Wear/Switch Heavy", 25000.0, 900000.0),
    ]
    print("\n--- PENALTY WEIGHT SENSITIVITY (Best of 5 seeds per regime) ---")
    for label, ws, wd in regimes:
        g_b = min((run_ga(int(s), w_sw=ws, w_duty=wd) for s in range(5)), key=lambda r: r[0])
        a_b = min((run_aco(int(s), w_sw=ws, w_duty=wd) for s in range(5)), key=lambda r: r[0])
        win = g_b if g_b[0] <= a_b[0] else a_b
        th = decode_bits(win[3])
        _, inf = simulate_uc(th, ws, wd, record_trace=True)
        print(
            f"{label:<18} | theta=({th[0]:.2f},{th[1]:.2f},{th[2]:.2f},{th[3]:.2f},{th[4]:.2f}) | "
            f"Fuel+SU=RM {inf['monetary']:10,.0f} | Sw={inf['switches']:2d} | "
            f"DutyErr={inf['duty_sq_err']:.4f} | Unmet={inf['unmet_mw']:.1f} MW"
        )

    # --- 4-Panel Technical Dashboard ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    evals = np.arange(1, ITERS + 1) * POP

    # Panel 1: Mean convergence curves ± 1 SD
    for name, runs in res.items():
        curves = np.array([r[2] for r in runs]) / 1e6
        mu, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        axes[0, 0].plot(evals, mu, linewidth=2, label=name)
        axes[0, 0].fill_between(evals, mu - sd, mu + sd, alpha=0.15)
    axes[0, 0].axhline(def_cost / 1e6, color="black", linestyle="--", linewidth=1.3,
                       label=f"Fixed theta=0.5 (RM {def_cost/1e6:.3f}M)")
    axes[0, 0].set(title="Mean Convergence ± 1 SD (20 Seeds, 20-Bit Space)",
                   xlabel="Fitness Evaluations", ylabel="Total Objective J(theta) [RM Millions]")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Panel 2: Parameter sweep
    x_pos = np.arange(3)
    axes[0, 1].errorbar(x_pos, np.array(ga_mu) / 1e6, yerr=np.array(ga_sd) / 1e6,
                        marker="o", capsize=4, label="GA p_mut (0.01 / 0.05 / 0.15)")
    axes[0, 1].errorbar(x_pos, np.array(aco_mu) / 1e6, yerr=np.array(aco_sd) / 1e6,
                        marker="s", capsize=4, label="ACO rho (0.05 / 0.20 / 0.50)")
    axes[0, 1].set(title="Parameter Study (Mean ± 1 SD, Same Budget)",
                   xlabel="Parameter Setting Level", ylabel="Final J(theta) [RM Millions]",
                   xticks=x_pos, xticklabels=["Low", "Mid", "High"])
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Panel 3: Best 12x24 commitment schedule
    axes[1, 0].imshow(best_info["u_mat"].T, aspect="auto", cmap="Greens", interpolation="nearest")
    axes[1, 0].set(
        title=f"Best 4-Zone Commitment (J = RM {best_info['total']/1e6:.3f}M)",
        xlabel="Hour (1–24)", ylabel="Generator",
        yticks=range(N_GEN), yticklabels=[n[:18] for n in GEN_NAMES],
        xticks=range(0, HOURS, 2), xticklabels=[str(h + 1) for h in range(0, HOURS, 2)],
    )

    # Panel 4: Tie-line hourly utilization (% of F_max)
    hrs = np.arange(1, HOURS + 1)
    for e, (_, _, fmax_e, _, lbl) in enumerate(TIE_LINES):
        util_pct = 100.0 * np.abs(best_info["f_net_mat"][:, e]) / fmax_e
        axes[1, 1].plot(hrs, util_pct, marker=".", linewidth=1.6, label=lbl)
    axes[1, 1].axhline(100.0, color="red", linestyle="--", linewidth=1.0, label="Thermal Limit (100%)")
    axes[1, 1].set(title="Tie-Line Corridor Utilization (Best Schedule)",
                   xlabel="Hour (1–24)", ylabel="Utilization (% of F_max)", ylim=(0, 108))
    axes[1, 1].legend(fontsize=8, ncol=2)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("pm_4zone_ga_vs_aco.png", dpi=150)
    plt.show()
