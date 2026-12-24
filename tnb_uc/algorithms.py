"""
algorithms.py — Optimization Algorithms in Plain C-Style Python (Direct 4-Bit Bitmasks)
Chromosome layout (equivalent to C: uint8_t population[POP_SIZE][num_generators]):
  chromosome[i] in 0b0000..0b1111 (0..15)
  b_i     = chromosome[i] / 15.0
  D_cut,i = cut_in_base_mw + cut_in_step_mw * chromosome[i]

Imports ONLY uc_model.py (zero classes, zero lambdas, zero list comprehensions).
"""

import random
import time

from uc_model import BITS_PER_GENERATOR, FOUR_BIT_MASK, evaluate_integer_chromosome_rm

# ===========================================================================
# Global Constants (C #define Style — Edit All Hyperparameters Right Here)
# ===========================================================================
POP_SIZE         = 100                                       # Population size / candidates per epoch
EPOCHS           = 50                                        # Total generations (1 cull/update per epoch)
EVAL_BUDGET      = POP_SIZE * EPOCHS                         # 5,000 total fitness evaluations per run

GA_KILL_FRAC     = 0.80                                      # Generational gap: cull bottom 80% every epoch
GA_SURVIVAL_FRAC = 1.00 - GA_KILL_FRAC                       # Keep top 20% survivors every epoch
GA_KEEP_TOP      = max(2, int(round(POP_SIZE * GA_SURVIVAL_FRAC)))
P_CROSSOVER      = 0.85                                      # GA single-point bitmask crossover probability
GA_PMUT          = {"kazarlis": 0.10, "gso": 0.025}          # Default per-bit XOR flip rate
GA_PMUT_SWEEP    = {
    "kazarlis": (0.005, 0.020, 0.050, 0.100, 0.200),
    "gso":      (0.005, 0.015, 0.025, 0.050, 0.100),
}

ACO_ELITE_FRAC   = 0.20                                      # Top 20% candidates update weight tables per epoch
ACO_ELITE_TOP    = max(1, int(round(POP_SIZE * ACO_ELITE_FRAC)))
ACO_RHO          = {"kazarlis": 0.20, "gso": 0.60}           # Default weight decay rate
TAU_MIN          = 0.05                                      # Minimum weight floor
ACO_Q_DEPOSIT    = {"kazarlis": 1.0e6, "gso": 1.0e8}         # Deposit scale matching RM/day magnitude
ACO_RHO_SWEEP    = (0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0)


def get_pair_cost(cost_and_chromosome):
    """Sort key helper: return the RM cost from a (cost, chromosome) tuple."""
    return cost_and_chromosome[0]


# ===========================================================================
# 1. Baseline: Uniform Random Search
# ===========================================================================
def run_random(seed, grid):
    """Baseline: uniform random N x 4-bit integers (0..15) under identical POP_SIZE x EPOCHS budget."""
    rng = random.Random(seed)
    num_generators = grid.num_generators
    start_time = time.perf_counter()

    best_cost = float("inf")
    best_chromosome = None
    best_cost_history = []

    for epoch in range(EPOCHS):
        for p in range(POP_SIZE):
            chromosome = []
            for station_index in range(num_generators):
                chromosome.append(rng.randint(0, FOUR_BIT_MASK))

            cost = evaluate_integer_chromosome_rm(chromosome, grid)
            if cost < best_cost:
                best_cost = cost
                best_chromosome = list(chromosome)

        best_cost_history.append(best_cost)

    elapsed = time.perf_counter() - start_time
    return best_chromosome, best_cost, best_cost_history, elapsed


# ===========================================================================
# 2. Truncation Genetic Algorithm (GA)
# ===========================================================================
def run_ga(seed, grid, p_mut=None):
    """
    Truncation GA on 4-bit integer array population[POP_SIZE][num_generators]:
      1. Evaluate all POP_SIZE chromosomes and sort lowest RM first
      2. Cull bottom GA_KILL_FRAC (80%), keep top GA_KEEP_TOP (20) survivors
      3. Pick two distinct parents via rng.sample(survivors, 2)
      4. Single-point bitmask crossover (&, |) + per-bit XOR mutation (^=)
    """
    rng = random.Random(seed)
    num_generators = grid.num_generators
    total_bits = grid.total_chromosome_bits
    if p_mut is None:
        mutation_rate = GA_PMUT[grid.mode]
    else:
        mutation_rate = p_mut

    start_time = time.perf_counter()

    # Step 0: Allocate initial population[POP_SIZE][num_generators]
    population = []
    for p in range(POP_SIZE):
        row = []
        for station_index in range(num_generators):
            row.append(rng.randint(0, FOUR_BIT_MASK))
        population.append(row)

    best_cost = float("inf")
    best_chromosome = None
    best_cost_history = []

    for epoch in range(EPOCHS):
        # Step 1: Evaluate every candidate and sort cheapest first
        scored_population = []
        for p in range(POP_SIZE):
            cost = evaluate_integer_chromosome_rm(population[p], grid)
            scored_population.append((cost, population[p]))
        scored_population.sort(key=get_pair_cost)

        if scored_population[0][0] < best_cost:
            best_cost = scored_population[0][0]
            best_chromosome = list(scored_population[0][1])
        best_cost_history.append(best_cost)

        # Step 2: Cull bottom 80%, keep top 20 survivors (elitism)
        survivors = []
        next_population = []
        for k in range(GA_KEEP_TOP):
            survivors.append(scored_population[k][1])
            next_population.append(list(scored_population[k][1]))

        # Step 3: Breed 80 new children from two distinct surviving parents
        while len(next_population) < POP_SIZE:
            parents = rng.sample(survivors, 2)
            parent_1 = parents[0]
            parent_2 = parents[1]

            if rng.random() < P_CROSSOVER:
                bit_cut = rng.randint(1, total_bits - 1)
                station_index = bit_cut // BITS_PER_GENERATOR
                bit_offset = bit_cut % BITS_PER_GENERATOR

                child = []
                for i in range(num_generators):
                    if i < station_index:
                        child.append(parent_1[i])
                    elif i > station_index:
                        child.append(parent_2[i])
                    else:
                        if bit_offset == 0:
                            child.append(parent_2[i])
                        else:
                            low_mask = (1 << (BITS_PER_GENERATOR - bit_offset)) - 1
                            high_mask = FOUR_BIT_MASK ^ low_mask
                            boundary_gene = (parent_1[i] & high_mask) | (parent_2[i] & low_mask)
                            child.append(boundary_gene)
            else:
                child = list(parent_1)

            # Step 4: Independent per-bit XOR mutation
            for i in range(num_generators):
                for bit in range(BITS_PER_GENERATOR):
                    if rng.random() < mutation_rate:
                        child[i] = child[i] ^ (1 << bit)

            next_population.append(child)

        population = next_population

    elapsed = time.perf_counter() - start_time
    return best_chromosome, best_cost, best_cost_history, elapsed


# ===========================================================================
# 3. Bit-Slot Ant Colony Optimization (ACO)
# ===========================================================================
def run_aco(seed, grid, rho=None):
    """
    Bit-Slot ACO on weight tables weight_zero[station][bit], weight_one[station][bit]:
      1. Sample POP_SIZE fresh bit-vectors from prob_one = w1 / (w0 + w1) via bitwise OR
      2. Evaluate all POP_SIZE candidates and sort lowest RM first
      3. Decay all weight_zero and weight_one by (1 - rho), floored at TAU_MIN
      4. Add Q / (cost + 1) from ONLY top ACO_ELITE_TOP candidates using bit test ((word >> bit) & 1)
    """
    rng = random.Random(seed)
    num_generators = grid.num_generators
    deposit_scale = ACO_Q_DEPOSIT[grid.mode]
    if rho is None:
        decay_rate = ACO_RHO[grid.mode]
    else:
        decay_rate = rho
    retention_factor = 1.0 - decay_rate

    start_time = time.perf_counter()

    # Step 0: Initialize weight_zero[num_generators][4] and weight_one[num_generators][4] to 1.0
    weight_zero = []
    weight_one = []
    for station_index in range(num_generators):
        weight_zero.append([1.0, 1.0, 1.0, 1.0])
        weight_one.append([1.0, 1.0, 1.0, 1.0])

    best_cost = float("inf")
    best_chromosome = None
    best_cost_history = []

    for epoch in range(EPOCHS):
        # Step 1: Sample POP_SIZE fresh candidates from bit weight ratios and evaluate
        candidates = []
        for p in range(POP_SIZE):
            chromosome = [0] * num_generators
            for station_index in range(num_generators):
                gene_word = 0
                for bit_index in range(BITS_PER_GENERATOR):
                    w0 = weight_zero[station_index][bit_index]
                    w1 = weight_one[station_index][bit_index]
                    prob_one = w1 / (w0 + w1)
                    if rng.random() < prob_one:
                        gene_word = gene_word | (1 << bit_index)
                chromosome[station_index] = gene_word

            cost = evaluate_integer_chromosome_rm(chromosome, grid)
            candidates.append((cost, chromosome))

        # Step 2: Sort cheapest first and update all-time best
        candidates.sort(key=get_pair_cost)
        if candidates[0][0] < best_cost:
            best_cost = candidates[0][0]
            best_chromosome = list(candidates[0][1])
        best_cost_history.append(best_cost)

        # Step 3: Decay previous tallies by (1 - rho), clamped at TAU_MIN floor
        for station_index in range(num_generators):
            for bit_index in range(BITS_PER_GENERATOR):
                decayed_zero = retention_factor * weight_zero[station_index][bit_index]
                if decayed_zero < TAU_MIN:
                    decayed_zero = TAU_MIN
                weight_zero[station_index][bit_index] = decayed_zero

                decayed_one = retention_factor * weight_one[station_index][bit_index]
                if decayed_one < TAU_MIN:
                    decayed_one = TAU_MIN
                weight_one[station_index][bit_index] = decayed_one

        # Step 4: Add Q / (cost + 1) from top ACO_ELITE_TOP candidates (bottom 80 discarded)
        for k in range(ACO_ELITE_TOP):
            cost = candidates[k][0]
            chromosome = candidates[k][1]
            deposit = deposit_scale / (cost + 1.0)
            for station_index in range(num_generators):
                gene_word = chromosome[station_index]
                for bit_index in range(BITS_PER_GENERATOR):
                    if ((gene_word >> bit_index) & 1) == 1:
                        weight_one[station_index][bit_index] += deposit
                    else:
                        weight_zero[station_index][bit_index] += deposit

    elapsed = time.perf_counter() - start_time
    return best_chromosome, best_cost, best_cost_history, elapsed
