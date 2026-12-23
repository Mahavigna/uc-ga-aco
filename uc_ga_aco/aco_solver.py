"""
aco_solver.py
-------------
Flat, procedural Ant Colony Optimization (ACO) operating on the exact same
16-bit parametric priority-rule encoding as GA.

Representation & update equations (matching the specification):
1. State:       16 pairs of pheromone weights (weight_0[j], weight_1[j]),
                one pair per bit slot j = 0..15, initialized to (1.0, 1.0).
2. Sampling:    For each ant k = 1..pop_size and each bit slot j = 0..15:
                    P(b_j = 1) = weight_1[j] / (weight_0[j] + weight_1[j])
                    b_j ~ Bernoulli(P(b_j = 1))
3. Evaluation:  Decode the same 16-bit vector -> theta -> evaluate J(theta).
4. Evaporation: Multiply all 32 weights by (1 - rho), with numerical underflow floor 1e-9:
                    weight_0[j] <- max(1e-9, (1 - rho) * weight_0[j])
                    weight_1[j] <- max(1e-9, (1 - rho) * weight_1[j])
5. Deposition:  For every ant k in the iteration, deposit delta = Q / (J(theta_k) + 1)
                onto the bit weights chosen by ant k:
                    if b_{k,j} == 1: weight_1[j] += delta
                    else:            weight_0[j] += delta

Exact evaluation budget per run = pop_size * n_iters (strictly matched with GA).
"""

import math
import random
import time
import problem_data as pd_cfg
from uc_simulator import decode_bits_to_theta, evaluate_bits, bits_to_str


def sample_ant_bits(weight_0, weight_1, rng):
    """Sample one 16-bit vector from the 16 independent bit-weight pairs."""
    n_bits = len(weight_0)
    bits = [0] * n_bits
    for j in range(n_bits):
        w0 = weight_0[j]
        w1 = weight_1[j]
        p1 = w1 / (w0 + w1)
        if rng.random() < p1:
            bits[j] = 1
    return bits


def evaporate_weights(weight_0, weight_1, rho, tau_floor=1e-9):
    """Apply uniform exponential evaporation factor (1 - rho) to all 16 bit pairs."""
    keep = 1.0 - rho
    for j in range(len(weight_0)):
        v0 = weight_0[j] * keep
        v1 = weight_1[j] * keep
        weight_0[j] = v0 if v0 > tau_floor else tau_floor
        weight_1[j] = v1 if v1 > tau_floor else tau_floor


def deposit_pheromone(weight_0, weight_1, ants, costs, q_const):
    """Deposit delta = Q / (J(theta) + 1) onto the chosen bit slots of each ant."""
    n_bits = len(weight_0)
    for k in range(len(ants)):
        delta = q_const / (costs[k] + 1.0)
        bits = ants[k]
        for j in range(n_bits):
            if bits[j] == 1:
                weight_1[j] += delta
            else:
                weight_0[j] += delta


def run_aco(
    seed,
    pop_size=pd_cfg.POP_SIZE,
    n_iters=pd_cfg.N_ITERS,
    rho=pd_cfg.ACO_DEFAULT_RHO,
    q_const=pd_cfg.ACO_DEFAULT_Q,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
    verbose=False,
):
    """
    Execute one complete ACO run for `n_iters` iterations of `pop_size` ants.
    Total fitness evaluations = pop_size * n_iters (strictly enforced).
    """
    rng = random.Random(int(seed))
    t0 = time.perf_counter()

    # 16 pairs of bit weights initialized symmetrically to (1.0, 1.0) -> p1 = 0.5
    weight_0 = [1.0] * pd_cfg.N_BITS
    weight_1 = [1.0] * pd_cfg.N_BITS

    best_cost = math.inf
    best_bits = None
    best_curve = []
    mean_curve = []
    n_evals = 0

    for it in range(n_iters):
        ants = [None] * pop_size
        costs = [0.0] * pop_size

        for k in range(pop_size):
            bits = sample_ant_bits(weight_0, weight_1, rng)
            c = evaluate_bits(bits, w_sw=w_sw, w_duty=w_duty, w_def=w_def)
            ants[k] = bits
            costs[k] = c
            n_evals += 1
            if c < best_cost:
                best_cost = c
                best_bits = bits[:]

        best_curve.append(best_cost)
        mean_curve.append(sum(costs) / float(pop_size))

        if verbose and (it == 0 or (it + 1) % 5 == 0 or it == n_iters - 1):
            th = decode_bits_to_theta(best_bits)
            print(
                f"  [ACO itr {it + 1:2d}/{n_iters} | evals={n_evals:4d}] "
                f"best J={best_cost:10.2f} RM | bits={bits_to_str(best_bits)} | "
                f"theta=({th[0]:.3f}, {th[1]:.3f}, {th[2]:.3f}, {th[3]:.3f})"
            )

        # Evaporate all bit weights by (1 - rho), then deposit Q / (J + 1)
        evaporate_weights(weight_0, weight_1, rho)
        deposit_pheromone(weight_0, weight_1, ants, costs, q_const)

    final_p1 = [
        weight_1[j] / (weight_0[j] + weight_1[j])
        for j in range(pd_cfg.N_BITS)
    ]

    runtime_s = time.perf_counter() - t0
    assert n_evals == pop_size * n_iters, f"Budget mismatch: {n_evals} != {pop_size * n_iters}"

    return {
        "method": "ACO",
        "seed": int(seed),
        "best_cost": best_cost,
        "best_bits": best_bits,
        "best_theta": decode_bits_to_theta(best_bits),
        "curve": best_curve,
        "mean_curve": mean_curve,
        "runtime_s": runtime_s,
        "n_evals": n_evals,
        "final_p1": final_p1,
        "final_weight_0": weight_0,
        "final_weight_1": weight_1,
    }
