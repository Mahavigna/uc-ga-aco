"""
baselines.py
------------
Flat, procedural baseline methods under the exact same objective and
evaluation budget as GA and ACO:
1. Fixed default parameter vector: theta = (0.5, 0.5, 0.5, 0.5).
2. Uniform random 16-bit search over `pop_size * n_iters` evaluations.
"""

import math
import random
import time
import problem_data as pd_cfg
from uc_simulator import decode_bits_to_theta, evaluate_bits, simulate_uc


def run_default_theta(
    theta=pd_cfg.DEFAULT_THETA,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
):
    """Evaluate the fixed un-tuned baseline theta = (0.5, 0.5, 0.5, 0.5)."""
    t0 = time.perf_counter()
    details = simulate_uc(
        theta,
        w_sw=w_sw,
        w_duty=w_duty,
        w_def=w_def,
        return_details=True,
    )
    runtime_s = time.perf_counter() - t0
    return {
        "method": "Default (0.5)^4",
        "best_cost": details["total_cost"],
        "best_theta": theta,
        "details": details,
        "runtime_s": runtime_s,
        "n_evals": 1,
    }


def run_random_search(
    seed,
    pop_size=pd_cfg.POP_SIZE,
    n_iters=pd_cfg.N_ITERS,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
):
    """
    Uniform random 16-bit search evaluated in `n_iters` batches of `pop_size`
    candidates so convergence curves align 1-to-1 with GA and ACO evaluation counts.
    """
    rng = random.Random(int(seed))
    t0 = time.perf_counter()

    best_cost = math.inf
    best_bits = None
    best_curve = []
    mean_curve = []
    n_evals = 0

    for _ in range(n_iters):
        batch_sum = 0.0
        for _ in range(pop_size):
            bits = [rng.randint(0, 1) for _ in range(pd_cfg.N_BITS)]
            c = evaluate_bits(bits, w_sw=w_sw, w_duty=w_duty, w_def=w_def)
            batch_sum += c
            n_evals += 1
            if c < best_cost:
                best_cost = c
                best_bits = bits[:]
        best_curve.append(best_cost)
        mean_curve.append(batch_sum / float(pop_size))

    runtime_s = time.perf_counter() - t0
    assert n_evals == pop_size * n_iters, f"Budget mismatch: {n_evals} != {pop_size * n_iters}"

    return {
        "method": "Random",
        "seed": int(seed),
        "best_cost": best_cost,
        "best_bits": best_bits,
        "best_theta": decode_bits_to_theta(best_bits),
        "curve": best_curve,
        "mean_curve": mean_curve,
        "runtime_s": runtime_s,
        "n_evals": n_evals,
    }
