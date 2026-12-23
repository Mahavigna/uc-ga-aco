"""
uc_simulator.py
---------------
Flat, procedural 16-bit decoder and deterministic 24-hour Unit Commitment (UC)
simulator shared identically by GA, ACO, and Baselines.

Key functions:
- decode_bits_to_theta(bits) -> (theta_1, theta_2, theta_3, theta_4) in [0, 1]^4
- simulate_uc(theta, ...)    -> scalar cost J(theta) or detailed schedule dict
- evaluate_bits(bits, ...)   -> decode + simulate -> scalar cost J(theta)
- exact_16bit_grid_search()  -> post-hoc verification across all 65,536 states
- verify_lambda_ed_gap()     -> post-hoc comparison of merit-order vs exact quadratic ED
"""

import math
import time
import problem_data as pd_cfg


def decode_bits_to_theta(bits):
    """
    Decode a 16-bit binary list [b0, b1, ..., b15] into 4 normalized weights
    theta = (theta_1, theta_2, theta_3, theta_4) in [0, 1]^4.

    Each 4-bit slice (b3, b2, b1, b0) is an MSB-first unsigned integer:
        q_k     = 8*b3 + 4*b2 + 2*b1 + 1*b0   in {0, 1, ..., 15}
        theta_k = q_k / 15.0                  in [0.0, 1.0]
    """
    q0 = (bits[0]  << 3) | (bits[1]  << 2) | (bits[2]  << 1) | bits[3]
    q1 = (bits[4]  << 3) | (bits[5]  << 2) | (bits[6]  << 1) | bits[7]
    q2 = (bits[8]  << 3) | (bits[9]  << 2) | (bits[10] << 1) | bits[11]
    q3 = (bits[12] << 3) | (bits[13] << 2) | (bits[14] << 1) | bits[15]
    inv15 = 1.0 / 15.0
    return (q0 * inv15, q1 * inv15, q2 * inv15, q3 * inv15)


def decode_bits_to_ints(bits):
    """Return the four 4-bit unsigned integers (q0, q1, q2, q3) in {0..15}^4."""
    q0 = (bits[0]  << 3) | (bits[1]  << 2) | (bits[2]  << 1) | bits[3]
    q1 = (bits[4]  << 3) | (bits[5]  << 2) | (bits[6]  << 1) | bits[7]
    q2 = (bits[8]  << 3) | (bits[9]  << 2) | (bits[10] << 1) | bits[11]
    q3 = (bits[12] << 3) | (bits[13] << 2) | (bits[14] << 1) | bits[15]
    return (q0, q1, q2, q3)


def bits_to_uint16(bits):
    """Pack a 16-bit list into a single unsigned integer in 0..65535."""
    val = 0
    for b in bits:
        val = (val << 1) | b
    return val


def uint16_to_bits(val):
    """Unpack an unsigned integer in 0..65535 into a 16-bit MSB-first list."""
    return [(val >> (15 - i)) & 1 for i in range(16)]


def bits_to_str(bits):
    """Format a 16-bit list as 4 space-separated 4-bit nibbles."""
    s = "".join("1" if b else "0" for b in bits)
    return f"{s[0:4]} {s[4:8]} {s[8:12]} {s[12:16]}"


def simulate_uc(
    theta,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
    return_details=False,
    return_feas=False,
):
    """
    Run the deterministic 24-hour priority-rule Unit Commitment simulator for
    a given 4-weight vector theta = (theta_1, theta_2, theta_3, theta_4).

    At each hour t = 0..23 (representing hours 1..24):
      1. Enforce hard minimum-up / minimum-down time locks from (u_prev, streak).
      2. Rank unlocked generators by ascending priority score:
             score_{g,t} = theta_1 * b_hat_g
                         + theta_2 * SU_hat_g * (1 - u_{g,t-1})
                         - theta_3 * u_{g,t-1}
                         + theta_4 * (r_{g,t-1} - r_g_target)
         with r_{g,0} = r_g_target (zero bias before hour 1) and
         r_{g,t-1} = (1 / (t-1)) * sum_{tau=1..t-1} u_{g,tau} for t >= 2.
         Ties break deterministically by ascending generator index g.
      3. Commit unlocked units in ascending score order until online P_max
         covers D_t + 0.10 * D_t.
      4. Dispatch committed units in merit order (ascending b_g) from P_min to P_max.
      5. Accumulate quadratic fuel cost, startup cost, switching transitions,
         duty-cycle squared error, and any reserve/load shortfall penalty.

    Returns:
      - float J(theta) when return_details=False (fast path for GA/ACO loops)
      - dict with full breakdown, 24x10 commitment matrix, and 24x10 MW matrix
        when return_details=True.
    """
    th1, th2, th3, th4 = theta

    # Local bindings for tight C-like loop speed
    p_min = pd_cfg.P_MIN
    p_max = pd_cfg.P_MAX
    a_coef = pd_cfg.A_COEF
    b_coef = pd_cfg.B_COEF
    c_coef = pd_cfg.C_COEF
    su_cost = pd_cfg.SU_COST
    min_up = pd_cfg.MIN_UP
    min_dn = pd_cfg.MIN_DN
    b_hat = pd_cfg.B_HAT
    su_hat = pd_cfg.SU_HAT
    merit = pd_cfg.MERIT_ORDER
    headroom = pd_cfg.HEADROOM
    r_target = pd_cfg.R_TARGET
    demand = pd_cfg.DEMAND
    req_cap = pd_cfg.REQ_CAP
    n_gen = pd_cfg.N_GEN
    hours = pd_cfg.HOURS

    u_prev = pd_cfg.INIT_STATE[:]
    streak = pd_cfg.INIT_STREAK[:]
    on_hrs = [0] * n_gen

    fuel_total = 0.0
    su_total = 0.0
    switches_per_gen = [0] * n_gen
    deficit_mw = 0.0

    if return_details:
        u_sched = []
        p_sched = []
        hourly_cap = []
        hourly_fuel = []
        hourly_su = []
        hourly_deficit = []

    for t in range(hours):
        req = req_cap[t]
        dem = demand[t]
        u_cur = [0] * n_gen
        cap = 0.0
        free_scored = []
        inv_t = 0.0 if t == 0 else (1.0 / t)

        # Step 1 & 2: apply MUT/MDT locks and score unlocked units
        for g in range(n_gen):
            up = u_prev[g]
            st = streak[g]
            if up == 1 and st < min_up[g]:
                u_cur[g] = 1
                cap += p_max[g]
            elif up == 0 and (-st < min_dn[g]):
                # Unit locked OFF by minimum down time
                pass
            else:
                r_prev = r_target[g] if t == 0 else (on_hrs[g] * inv_t)
                sc = (
                    th1 * b_hat[g]
                    + th2 * su_hat[g] * (1 - up)
                    - th3 * up
                    + th4 * (r_prev - r_target[g])
                )
                free_scored.append((sc, g))

        # Step 3: commit unlocked units in ascending score order until cap >= req
        if cap < req:
            free_scored.sort()
            for _, g in free_scored:
                u_cur[g] = 1
                cap += p_max[g]
                if cap >= req:
                    break

        hour_def = 0.0
        if cap < req:
            hour_def += (req - cap)

        # Step 4: merit-order MW dispatch
        p = [0.0] * n_gen
        p_sum = 0.0
        for g in range(n_gen):
            if u_cur[g]:
                p[g] = p_min[g]
                p_sum += p_min[g]

        rem = dem - p_sum
        if rem > 0.0:
            for g in merit:
                if u_cur[g]:
                    hr = headroom[g]
                    if rem >= hr:
                        p[g] += hr
                        rem -= hr
                    else:
                        p[g] += rem
                        rem = 0.0
                        break
        if rem > 1e-9:
            hour_def += rem
        elif rem < -1e-9:
            # Over-generation penalty (mathematically 0 on Kazarlis 10-unit: sum(P_min)=440 < 700)
            hour_def += (-rem)

        deficit_mw += hour_def

        # Step 5: hourly fuel cost, startup cost, switching count, streak update
        hour_fuel = 0.0
        hour_su = 0.0
        for g in range(n_gen):
            ug = u_cur[g]
            up = u_prev[g]
            if ug:
                pg = p[g]
                hour_fuel += a_coef[g] + b_coef[g] * pg + c_coef[g] * pg * pg
                on_hrs[g] += 1
                if not up:
                    hour_su += su_cost[g]
                    switches_per_gen[g] += 1
                    streak[g] = 1
                else:
                    streak[g] += 1
            else:
                if up:
                    switches_per_gen[g] += 1
                    streak[g] = -1
                else:
                    streak[g] -= 1
            u_prev[g] = ug

        fuel_total += hour_fuel
        su_total += hour_su

        if return_details:
            u_sched.append(u_cur)
            p_sched.append(p)
            hourly_cap.append(cap)
            hourly_fuel.append(hour_fuel)
            hourly_su.append(hour_su)
            hourly_deficit.append(hour_def)

    total_switches = sum(switches_per_gen)
    r_final = [on_hrs[g] / float(hours) for g in range(n_gen)]
    duty_sq_err = 0.0
    for g in range(n_gen):
        diff = r_final[g] - r_target[g]
        duty_sq_err += diff * diff

    monetary_cost = fuel_total + su_total
    sw_penalty = w_sw * total_switches
    duty_penalty = w_duty * duty_sq_err
    def_penalty = w_def * deficit_mw
    total_cost = monetary_cost + sw_penalty + duty_penalty + def_penalty

    if not return_details:
        if return_feas:
            return total_cost, (deficit_mw <= 1e-9)
        return total_cost

    return {
        "theta": theta,
        "total_cost": total_cost,
        "monetary_cost": monetary_cost,
        "fuel_cost": fuel_total,
        "startup_cost": su_total,
        "total_switches": total_switches,
        "switches_per_gen": switches_per_gen,
        "sw_penalty": sw_penalty,
        "duty_sq_err": duty_sq_err,
        "duty_penalty": duty_penalty,
        "deficit_mw": deficit_mw,
        "deficit_penalty": def_penalty,
        "feasible": (deficit_mw <= 1e-9),
        "r_final": r_final,
        "on_hours": on_hrs,
        "u_sched": u_sched,
        "p_sched": p_sched,
        "hourly_cap": hourly_cap,
        "hourly_fuel": hourly_fuel,
        "hourly_su": hourly_su,
        "hourly_deficit": hourly_deficit,
    }


def evaluate_bits(
    bits,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
):
    """Shared objective function J(theta(bits)) called identically by GA, ACO, and Random."""
    theta = decode_bits_to_theta(bits)
    return simulate_uc(theta, w_sw=w_sw, w_duty=w_duty, w_def=w_def, return_details=False)


def verify_schedule_constraints(details):
    """
    Independent post-hoc verifier checking every hard constraint on a schedule dict:
    1. Power balance: sum_g P_{g,t} == D_t
    2. Spinning reserve: sum_g u_{g,t} * P_max_g >= D_t + 0.10 * D_t
    3. Generation limits: u_{g,t} * P_min_g <= P_{g,t} <= u_{g,t} * P_max_g
    4. Minimum up time & minimum down time across all 24 hours and all 10 units
    Returns (all_ok: bool, report: dict).
    """
    u_sched = details["u_sched"]
    p_sched = details["p_sched"]
    n_gen = pd_cfg.N_GEN
    hours = pd_cfg.HOURS

    max_balance_err = 0.0
    max_reserve_shortfall = 0.0
    limit_violations = 0
    mut_violations = 0
    mdt_violations = 0

    prev_u = pd_cfg.INIT_STATE[:]
    streak = pd_cfg.INIT_STREAK[:]

    for t in range(hours):
        u_t = u_sched[t]
        p_t = p_sched[t]
        bal_err = abs(sum(p_t) - pd_cfg.DEMAND[t])
        if bal_err > max_balance_err:
            max_balance_err = bal_err
        cap = sum(pd_cfg.P_MAX[g] for g in range(n_gen) if u_t[g])
        shortfall = max(0.0, pd_cfg.REQ_CAP[t] - cap)
        if shortfall > max_reserve_shortfall:
            max_reserve_shortfall = shortfall

        for g in range(n_gen):
            if u_t[g]:
                if p_t[g] < pd_cfg.P_MIN[g] - 1e-6 or p_t[g] > pd_cfg.P_MAX[g] + 1e-6:
                    limit_violations += 1
            else:
                if abs(p_t[g]) > 1e-9:
                    limit_violations += 1

            if u_t[g] != prev_u[g]:
                if prev_u[g] == 1 and streak[g] < pd_cfg.MIN_UP[g]:
                    mut_violations += 1
                if prev_u[g] == 0 and (-streak[g]) < pd_cfg.MIN_DN[g]:
                    mdt_violations += 1
                streak[g] = 1 if u_t[g] == 1 else -1
            else:
                streak[g] = (streak[g] + 1) if u_t[g] == 1 else (streak[g] - 1)
            prev_u[g] = u_t[g]

    all_ok = (
        max_balance_err <= 1e-6
        and max_reserve_shortfall <= 1e-6
        and limit_violations == 0
        and mut_violations == 0
        and mdt_violations == 0
    )
    return all_ok, {
        "max_balance_err_mw": max_balance_err,
        "max_reserve_shortfall_mw": max_reserve_shortfall,
        "limit_violations": limit_violations,
        "mut_violations": mut_violations,
        "mdt_violations": mdt_violations,
    }


def verify_lambda_ed_gap(u_sched):
    """
    Post-hoc verification: solve exact convex quadratic Economic Dispatch
    (lambda-iteration / bisection on dF_g/dP_g = b_g + 2*c_g*P_g = lambda)
    for a fixed 24x10 commitment matrix u_sched, and compare its total fuel cost
    against our fast merit-order dispatch.
    """
    exact_fuel = 0.0
    for t in range(pd_cfg.HOURS):
        u_t = u_sched[t]
        dem = pd_cfg.DEMAND[t]
        online = [g for g in range(pd_cfg.N_GEN) if u_t[g]]

        # Bisection on incremental cost lambda
        lo = min(pd_cfg.B_COEF[g] + 2.0 * pd_cfg.C_COEF[g] * pd_cfg.P_MIN[g] for g in online) - 1.0
        hi = max(pd_cfg.B_COEF[g] + 2.0 * pd_cfg.C_COEF[g] * pd_cfg.P_MAX[g] for g in online) + 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            p_tot = 0.0
            for g in online:
                pg = (mid - pd_cfg.B_COEF[g]) / (2.0 * pd_cfg.C_COEF[g])
                if pg < pd_cfg.P_MIN[g]:
                    pg = pd_cfg.P_MIN[g]
                elif pg > pd_cfg.P_MAX[g]:
                    pg = pd_cfg.P_MAX[g]
                p_tot += pg
            if p_tot < dem:
                lo = mid
            else:
                hi = mid

        lam = 0.5 * (lo + hi)
        for g in online:
            pg = (lam - pd_cfg.B_COEF[g]) / (2.0 * pd_cfg.C_COEF[g])
            if pg < pd_cfg.P_MIN[g]:
                pg = pd_cfg.P_MIN[g]
            elif pg > pd_cfg.P_MAX[g]:
                pg = pd_cfg.P_MAX[g]
            exact_fuel += pd_cfg.A_COEF[g] + pd_cfg.B_COEF[g] * pg + pd_cfg.C_COEF[g] * pg * pg

    return exact_fuel


def exact_16bit_grid_search(
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
):
    """
    Post-hoc verification tool ONLY (never called by GA, ACO, or Baselines).
    Exhaustively scans all 2^16 = 65,536 discrete 16-bit parameter vectors to
    characterize the true search landscape: global minimum J*, feasibility rate,
    number of global-optimal states, unique objective values, and Hamming-1 local optima.
    """
    t0 = time.perf_counter()
    vals = [i / 15.0 for i in range(16)]
    costs = [0.0] * 65536
    feasible_count = 0
    best_cost = math.inf
    best_idx = 0

    idx = 0
    for i0 in range(16):
        v0 = vals[i0]
        for i1 in range(16):
            v1 = vals[i1]
            for i2 in range(16):
                v2 = vals[i2]
                for i3 in range(16):
                    c, is_feas = simulate_uc(
                        (v0, v1, v2, vals[i3]),
                        w_sw=w_sw,
                        w_duty=w_duty,
                        w_def=w_def,
                        return_feas=True,
                    )
                    costs[idx] = c
                    if is_feas:
                        feasible_count += 1
                    if c < best_cost:
                        best_cost = c
                        best_idx = idx
                    idx += 1

    # Count states within 1.0 RM of exact 16-bit global minimum and Hamming-1 local optima
    n_global_opt = 0
    n_local_opt = 0
    opt_bit_sums = [0] * 16
    for i in range(65536):
        ci = costs[i]
        if ci <= best_cost + 1.0:
            n_global_opt += 1
            for b in range(16):
                opt_bit_sums[b] += (i >> (15 - b)) & 1
        is_lmin = True
        for bit in range(16):
            if costs[i ^ (1 << bit)] < ci - 1e-9:
                is_lmin = False
                break
        if is_lmin:
            n_local_opt += 1

    global_opt_bit_freq = [s / float(n_global_opt) for s in opt_bit_sums]
    unique_levels = len(set(round(c, 2) for c in costs))
    best_bits = uint16_to_bits(best_idx)
    best_theta = decode_bits_to_theta(best_bits)
    best_details = simulate_uc(best_theta, w_sw=w_sw, w_duty=w_duty, w_def=w_def, return_details=True)

    return {
        "best_cost": best_cost,
        "best_bits": best_bits,
        "best_ints": decode_bits_to_ints(best_bits),
        "best_theta": best_theta,
        "best_details": best_details,
        "feasible_count": feasible_count,
        "feasible_pct": 100.0 * feasible_count / 65536.0,
        "n_global_opt_states": n_global_opt,
        "global_opt_pct": 100.0 * n_global_opt / 65536.0,
        "global_opt_bit_freq": global_opt_bit_freq,
        "n_local_optima": n_local_opt,
        "unique_cost_levels": unique_levels,
        "sweep_time_s": time.perf_counter() - t0,
    }
