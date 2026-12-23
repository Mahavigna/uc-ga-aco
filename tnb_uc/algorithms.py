"""
algorithms.py — Optimization Algorithms Using Direct C-Style Globals & 4-Bit Bitmasks
Chromosome layout (equivalent to C: uint8_t pop[POP_SIZE][N_GEN]):
  q[i] in 0b0000..0b1111 (0..15)  ->  b_i = q[i] / 15.0  ->  D_cut,i = D_base + D_step * q[i]
  - GA crossover : direct bitmask (&, |) across two DISTINCT parents via rng.sample(survivors, 2)
  - GA mutation  : direct XOR bit flip   q[i] ^= (1 << bit)
  - ACO sampling : direct bitwise OR     word |= (1 << bit)
  - ACO deposit  : direct bit shift test (q[i] >> bit) & 1

Imports ONLY uc_model.py (zero classes, zero config wrappers, zero CSV/plotting logic).
"""

import random
import time

from uc_model import BIT_MASK_4, BITS_PER_GEN, GridModel, evaluate_q_rm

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
    n_gen = grid.n_gen
    t0 = time.perf_counter()
    best_cost, best_q = float("inf"), None
    hist_best = []

    for _ in range(EPOCHS):
        for _ in range(POP_SIZE):
            q = [rng.randint(0, BIT_MASK_4) for _ in range(n_gen)]
            c = evaluate_q_rm(q, grid)
            if c < best_cost:
                best_cost, best_q = c, q[:]
        hist_best.append(best_cost)

    return best_q, best_cost, hist_best, time.perf_counter() - t0


def run_ga(seed: int, grid: GridModel, p_mut: float = None):
    """
    Truncation GA on 4-bit integer array pop[POP_SIZE][N_GEN]:
      - Every epoch (1 generation): evaluate POP_SIZE, cull bottom GA_KILL_FRAC, keep GA_KEEP_TOP
      - Pick TWO DISTINCT parents via rng.sample(survivors, 2) (zero self-mating)
      - Single-point bitmask crossover (&, |) + XOR bit-flip mutation (^=)
    """
    rng = random.Random(seed)
    n_gen, n_bits = grid.n_gen, grid.n_bits
    pm = GA_PMUT[grid.mode] if p_mut is None else p_mut
    t0 = time.perf_counter()

    pop = [[rng.randint(0, BIT_MASK_4) for _ in range(n_gen)] for _ in range(POP_SIZE)]
    best_cost, best_q = float("inf"), None
    hist_best = []

    for _ in range(EPOCHS):
        scored = sorted(((evaluate_q_rm(q, grid), q) for q in pop), key=lambda x: x[0])
        if scored[0][0] < best_cost:
            best_cost, best_q = scored[0][0], scored[0][1][:]
        hist_best.append(best_cost)

        survivors = [q for _, q in scored[:GA_KEEP_TOP]]
        next_pop = [q[:] for q in survivors]

        while len(next_pop) < POP_SIZE:
            p1, p2 = rng.sample(survivors, 2)               # Guarantees p1 != p2 (no inbreeding)
            if rng.random() < P_CROSSOVER:
                bit_cut = rng.randint(1, n_bits - 1)
                idx, offset = divmod(bit_cut, BITS_PER_GEN)
                if offset == 0:
                    child = p1[:idx] + p2[idx:]
                else:
                    lo_mask = (1 << (BITS_PER_GEN - offset)) - 1
                    hi_mask = BIT_MASK_4 ^ lo_mask
                    mid = (p1[idx] & hi_mask) | (p2[idx] & lo_mask)
                    child = p1[:idx] + [mid] + p2[idx + 1:]
            else:
                child = p1[:]

            for i in range(n_gen):
                for bit in range(BITS_PER_GEN):
                    if rng.random() < pm:
                        child[i] ^= (1 << bit)              # Direct C-style XOR bit flip
            next_pop.append(child)
        pop = next_pop

    return best_q, best_cost, hist_best, time.perf_counter() - t0


def run_aco(seed: int, grid: GridModel, rho: float = None):
    """
    Bit-Slot ACO on pheromone tables w0[station][bit], w1[station][bit] (bit 0=LSB .. 3=MSB):
      - Every epoch: sample POP_SIZE ants via bitwise OR (word |= 1 << bit)
      - Evaporate pheromones by (1 - rho), floored at TAU_MIN
      - Deposit Q / (cost + 1) on top ACO_ELITE_TOP ants via bit test ((word >> bit) & 1)
    """
    rng = random.Random(seed)
    n_gen = grid.n_gen
    q_dep = ACO_Q_DEPOSIT[grid.mode]
    evap = 1.0 - (ACO_RHO[grid.mode] if rho is None else rho)
    t0 = time.perf_counter()

    w0 = [[1.0] * BITS_PER_GEN for _ in range(n_gen)]
    w1 = [[1.0] * BITS_PER_GEN for _ in range(n_gen)]
    best_cost, best_q = float("inf"), None
    hist_best = []

    for _ in range(EPOCHS):
        ants = []
        for _ in range(POP_SIZE):
            q = [0] * n_gen
            for i in range(n_gen):
                word = 0
                for bit in range(BITS_PER_GEN):
                    if rng.random() < (w1[i][bit] / (w0[i][bit] + w1[i][bit])):
                        word |= (1 << bit)
                q[i] = word
            ants.append((evaluate_q_rm(q, grid), q))
        ants.sort(key=lambda x: x[0])

        if ants[0][0] < best_cost:
            best_cost, best_q = ants[0][0], ants[0][1][:]
        hist_best.append(best_cost)

        for i in range(n_gen):
            for bit in range(BITS_PER_GEN):
                w0[i][bit] = max(TAU_MIN, evap * w0[i][bit])
                w1[i][bit] = max(TAU_MIN, evap * w1[i][bit])

        for c, q in ants[:ACO_ELITE_TOP]:
            dep = q_dep / (c + 1.0)
            for i in range(n_gen):
                word = q[i]
                for bit in range(BITS_PER_GEN):
                    if (word >> bit) & 1:
                        w1[i][bit] += dep
                    else:
                        w0[i][bit] += dep

    return best_q, best_cost, hist_best, time.perf_counter() - t0
