"""
ga_solver.py
------------
Flat, procedural Genetic Algorithm (GA) operating on the shared 16-bit
parametric priority-rule encoding.

Operators (matching the specification):
1. Initialization: POP_SIZE uniform random 16-bit strings.
2. Evaluation:     decode 4-bit slices -> theta -> evaluate J(theta).
3. Elitism:        copy top `elitism` best chromosomes unchanged into next generation.
4. Selection:      k-way tournament selection (ordinal / shift-invariant).
5. Crossover:      single-point crossover at cut m in {1..15}, keeping m and 16-m bits.
6. Mutation:       independent per-bit flip with probability p_mut.

Exact evaluation budget per run = pop_size * n_iters (no hidden extra evaluations).
"""

import math
import random
import time
import problem_data as pd_cfg
from uc_simulator import decode_bits_to_theta, evaluate_bits, bits_to_str


def create_random_chromosome(rng, n_bits=pd_cfg.N_BITS):
    """Create one uniform random binary chromosome as a flat list of 0/1 ints."""
    return [rng.randint(0, 1) for _ in range(n_bits)]


def tournament_select(population, costs, tour_k, rng):
    """Select one parent via k-way minimization tournament."""
    pop_n = len(population)
    best_i = rng.randrange(pop_n)
    best_c = costs[best_i]
    for _ in range(tour_k - 1):
        cand_i = rng.randrange(pop_n)
        if costs[cand_i] < best_c:
            best_i = cand_i
            best_c = costs[cand_i]
    return population[best_i]


def single_point_crossover(parent1, parent2, p_cross, rng):
    """
    Single-point crossover at bit index m in {1, ..., 15}:
      child1 = parent1[0:m] + parent2[m:16]   (m bits from p1, 16-m bits from p2)
      child2 = parent2[0:m] + parent1[m:16]   (m bits from p2, 16-m bits from p1)
    """
    n_bits = len(parent1)
    if rng.random() < p_cross:
        m = rng.randint(1, n_bits - 1)
        child1 = parent1[:m] + parent2[m:]
        child2 = parent2[:m] + parent1[m:]
        return child1, child2
    return parent1[:], parent2[:]


def bit_flip_mutate(chrom, p_mut, rng):
    """Flip each bit independently with probability p_mut (in-place on copy)."""
    for j in range(len(chrom)):
        if rng.random() < p_mut:
            chrom[j] ^= 1
    return chrom


def run_ga(
    seed,
    pop_size=pd_cfg.POP_SIZE,
    n_iters=pd_cfg.N_ITERS,
    p_cross=pd_cfg.GA_DEFAULT_P_CROSS,
    p_mut=pd_cfg.GA_DEFAULT_P_MUT,
    tour_k=pd_cfg.GA_DEFAULT_TOUR_K,
    elitism=pd_cfg.GA_DEFAULT_ELITISM,
    w_sw=pd_cfg.DEFAULT_W_SW,
    w_duty=pd_cfg.DEFAULT_W_DUTY,
    w_def=pd_cfg.DEFAULT_W_DEFICIT,
    verbose=False,
):
    """
    Execute one complete GA run for `n_iters` generations of size `pop_size`.
    Total fitness evaluations = pop_size * n_iters (strictly enforced).
    """
    rng = random.Random(int(seed))
    t0 = time.perf_counter()

    population = [create_random_chromosome(rng) for _ in range(pop_size)]
    best_cost = math.inf
    best_bits = None
    best_curve = []
    mean_curve = []
    n_evals = 0

    for gen in range(n_iters):
        # Evaluate current population (exactly pop_size evaluations per generation)
        costs = [0.0] * pop_size
        for i in range(pop_size):
            c = evaluate_bits(population[i], w_sw=w_sw, w_duty=w_duty, w_def=w_def)
            costs[i] = c
            n_evals += 1
            if c < best_cost:
                best_cost = c
                best_bits = population[i][:]

        best_curve.append(best_cost)
        mean_curve.append(sum(costs) / float(pop_size))

        if verbose and (gen == 0 or (gen + 1) % 5 == 0 or gen == n_iters - 1):
            th = decode_bits_to_theta(best_bits)
            print(
                f"  [GA  gen {gen + 1:2d}/{n_iters} | evals={n_evals:4d}] "
                f"best J={best_cost:10.2f} RM | bits={bits_to_str(best_bits)} | "
                f"theta=({th[0]:.3f}, {th[1]:.3f}, {th[2]:.3f}, {th[3]:.3f})"
            )

        # Skip building an unused generation after the final evaluation budget is spent
        if gen == n_iters - 1:
            break

        # Build next generation: elitism + tournament + single-point crossover + bit-flip mutation
        next_pop = []
        if elitism > 0:
            ranked = sorted(range(pop_size), key=lambda i: costs[i])
            for e in range(min(elitism, pop_size)):
                next_pop.append(population[ranked[e]][:])

        while len(next_pop) < pop_size:
            p1 = tournament_select(population, costs, tour_k, rng)
            p2 = tournament_select(population, costs, tour_k, rng)
            c1, c2 = single_point_crossover(p1, p2, p_cross, rng)
            bit_flip_mutate(c1, p_mut, rng)
            next_pop.append(c1)
            if len(next_pop) < pop_size:
                bit_flip_mutate(c2, p_mut, rng)
                next_pop.append(c2)

        population = next_pop

    # Final bit-1 frequencies across the terminal GA population (for diagnostic comparison)
    final_bit_freq = [
        sum(ind[j] for ind in population) / float(pop_size)
        for j in range(pd_cfg.N_BITS)
    ]

    runtime_s = time.perf_counter() - t0
    assert n_evals == pop_size * n_iters, f"Budget mismatch: {n_evals} != {pop_size * n_iters}"

    return {
        "method": "GA",
        "seed": int(seed),
        "best_cost": best_cost,
        "best_bits": best_bits,
        "best_theta": decode_bits_to_theta(best_bits),
        "curve": best_curve,
        "mean_curve": mean_curve,
        "runtime_s": runtime_s,
        "n_evals": n_evals,
        "final_bit_freq": final_bit_freq,
    }
