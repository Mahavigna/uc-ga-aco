"""
algorithms.py — Optimization Algorithms Using Direct C-Style Globals & 4-Bit Bitmasks
Chromosome layout (equivalent to C: uint8_t population[POPULATION_SIZE][num_generators]):
  q[i] in 0b0000..0b1111 (0..15)  ->  b_i = q[i] / 15.0  ->  D_cut,i = cut_in_base_mw + cut_in_step_mw * q[i]
  - GA crossover : direct bitmask (&, |) across two DISTINCT parents via rng.sample(survivors, 2)
  - GA mutation  : direct XOR bit flip   child[i] ^= (1 << bit)
  - ACO sampling : direct bitwise OR     word |= (1 << bit)
  - ACO deposit  : direct bit shift test (word >> bit) & 1

Imports ONLY uc_model.py (zero classes, zero config wrappers, zero CSV/plotting logic).
"""

import random
import time

from uc_model import BITS_PER_GENERATOR, FOUR_BIT_MASK, GridModel, evaluate_integer_chromosome_rm

# ===========================================================================
# Global Constants (C #define Style — Edit All Hyperparameters Right Here)
# ===========================================================================
POP_SIZE         = 100                                       # Population size / ants per epoch
EPOCHS           = 50                                        # Total generations (1 cull/deposit per epoch)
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

ACO_ELITE_FRAC   = 0.20                                      # Top 20% elite ants deposit pheromone per epoch
ACO_ELITE_TOP    = max(1, int(round(POP_SIZE * ACO_ELITE_FRAC)))
ACO_RHO          = {"kazarlis": 0.20, "gso": 0.60}           # Default pheromone evaporation rate
TAU_MIN          = 0.05                                      # Minimum pheromone floor
ACO_Q_DEPOSIT    = {"kazarlis": 1.0e6, "gso": 1.0e8}         # Deposit scale matching RM/day magnitude
ACO_RHO_SWEEP    = (0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0)


# ===========================================================================
# 3 Search Algorithms (All Operating Directly on 4-Bit Integer Arrays q[N])
# ===========================================================================
def run_random(seed: int, grid: GridModel):
    """Baseline: uniform random N x 4-bit integers (0b0000..0b1111) under POP_SIZE x EPOCHS budget."""
    rng = random.Random(seed)
    num_generators = grid.num_generators
    start_time = time.perf_counter()
    best_cost, best_chromosome = float("inf"), None
    best_cost_history = []

    for _ in range(EPOCHS):
        for _ in range(POP_SIZE):
            chromosome = [rng.randint(0, FOUR_BIT_MASK) for _ in range(num_generators)]
            cost = evaluate_integer_chromosome_rm(chromosome, grid)
            if cost < best_cost:
                best_cost, best_chromosome = cost, chromosome[:]
        best_cost_history.append(best_cost)

    return best_chromosome, best_cost, best_cost_history, time.perf_counter() - start_time


def run_ga(seed: int, grid: GridModel, p_mut: float = None):
    """
    Truncation GA on 4-bit integer array population[POP_SIZE][num_generators]:
      - Every epoch (1 generation): evaluate POP_SIZE, cull bottom GA_KILL_FRAC, keep GA_KEEP_TOP
      - Pick TWO DISTINCT parents via rng.sample(survivors, 2) (zero self-mating)
      - Single-point bitmask crossover (&, |) + XOR bit-flip mutation (^=)
    """
    rng = random.Random(seed)
    num_generators = grid.num_generators
    total_bits     = grid.total_chromosome_bits
    mutation_rate  = GA_PMUT[grid.mode] if p_mut is None else p_mut
    start_time = time.perf_counter()

    population = [[rng.randint(0, FOUR_BIT_MASK) for _ in range(num_generators)] for _ in range(POP_SIZE)]
    best_cost, best_chromosome = float("inf"), None
    best_cost_history = []

    for _ in range(EPOCHS):
        scored_population = sorted(
            ((evaluate_integer_chromosome_rm(chromosome, grid), chromosome) for chromosome in population),
            key=lambda item: item[0],
        )
        if scored_population[0][0] < best_cost:
            best_cost, best_chromosome = scored_population[0][0], scored_population[0][1][:]
        best_cost_history.append(best_cost)

        survivors       = [chromosome for _, chromosome in scored_population[:GA_KEEP_TOP]]
        next_population = [chromosome[:] for chromosome in survivors]

        while len(next_population) < POP_SIZE:
            parent_1, parent_2 = rng.sample(survivors, 2)        # Guarantees distinct parents (no inbreeding)
            if rng.random() < P_CROSSOVER:
                bit_cut = rng.randint(1, total_bits - 1)
                station_index, bit_offset = divmod(bit_cut, BITS_PER_GENERATOR)
                if bit_offset == 0:
                    child = parent_1[:station_index] + parent_2[station_index:]
                else:
                    low_mask  = (1 << (BITS_PER_GENERATOR - bit_offset)) - 1
                    high_mask = FOUR_BIT_MASK ^ low_mask
                    boundary_gene = (parent_1[station_index] & high_mask) | (parent_2[station_index] & low_mask)
                    child = parent_1[:station_index] + [boundary_gene] + parent_2[station_index + 1:]
            else:
                child = parent_1[:]

            for station_index in range(num_generators):
                for bit_index in range(BITS_PER_GENERATOR):
                    if rng.random() < mutation_rate:
                        child[station_index] ^= (1 << bit_index)  # Direct C-style XOR bit flip
            next_population.append(child)
        population = next_population

    return best_chromosome, best_cost, best_cost_history, time.perf_counter() - start_time


def run_aco(seed: int, grid: GridModel, rho: float = None):
    """
    Bit-Slot ACO on weight tables weight_zero[station][bit], weight_one[station][bit] (bit 0=LSB .. 3=MSB):
      - Every epoch: sample POP_SIZE fresh solutions via bitwise OR (gene_word |= 1 << bit)
      - Decay weights by (1 - rho), floored at TAU_MIN
      - Add Q / (cost + 1) on top ACO_ELITE_TOP solutions via bit test ((gene_word >> bit) & 1)
    """
    rng = random.Random(seed)
    num_generators  = grid.num_generators
    deposit_scale   = ACO_Q_DEPOSIT[grid.mode]
    retention_factor = 1.0 - (ACO_RHO[grid.mode] if rho is None else rho)
    start_time = time.perf_counter()

    weight_zero = [[1.0] * BITS_PER_GENERATOR for _ in range(num_generators)]
    weight_one  = [[1.0] * BITS_PER_GENERATOR for _ in range(num_generators)]
    best_cost, best_chromosome = float("inf"), None
    best_cost_history = []

    for _ in range(EPOCHS):
        candidates = []
        for _ in range(POP_SIZE):
            chromosome = [0] * num_generators
            for station_index in range(num_generators):
                gene_word = 0
                for bit_index in range(BITS_PER_GENERATOR):
                    prob_one = weight_one[station_index][bit_index] / (
                        weight_zero[station_index][bit_index] + weight_one[station_index][bit_index]
                    )
                    if rng.random() < prob_one:
                        gene_word |= (1 << bit_index)
                chromosome[station_index] = gene_word
            candidates.append((evaluate_integer_chromosome_rm(chromosome, grid), chromosome))
        candidates.sort(key=lambda item: item[0])

        if candidates[0][0] < best_cost:
            best_cost, best_chromosome = candidates[0][0], candidates[0][1][:]
        best_cost_history.append(best_cost)

        for station_index in range(num_generators):
            for bit_index in range(BITS_PER_GENERATOR):
                weight_zero[station_index][bit_index] = max(TAU_MIN, retention_factor * weight_zero[station_index][bit_index])
                weight_one[station_index][bit_index]  = max(TAU_MIN, retention_factor * weight_one[station_index][bit_index])

        for cost, chromosome in candidates[:ACO_ELITE_TOP]:
            deposit = deposit_scale / (cost + 1.0)
            for station_index in range(num_generators):
                gene_word = chromosome[station_index]
                for bit_index in range(BITS_PER_GENERATOR):
                    if (gene_word >> bit_index) & 1:
                        weight_one[station_index][bit_index] += deposit
                    else:
                        weight_zero[station_index][bit_index] += deposit

    return best_chromosome, best_cost, best_cost_history, time.perf_counter() - start_time
