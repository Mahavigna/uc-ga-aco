# EEM349 Mini Project — Parametric Priority-Rule Unit Commitment (GA vs. ACO)

Flat, procedural multi-file Python implementation comparing a **Genetic Algorithm (GA)** and **Ant Colony Optimization (ACO)** on a 10-generator, 24-hour thermal Unit Commitment (UC) problem using a shared 16-bit parametric priority-rule encoding.

## File Structure

- `problem_data.py` — Kazarlis (1996) 10-generator thermal fleet data, 24-hour load profile, 10% spinning reserve, class-balanced duty-cycle targets, and shared experimental parameters.
- `uc_simulator.py` — 16-bit binary decoder (`8*b3 + 4*b2 + 2*b1 + b0`, divided by 15), deterministic 24-hour priority-rule UC simulator (MUT/MDT locks, reserve coverage, merit-order dispatch, composite objective `J(theta)`), independent hard-constraint verifier, and post-hoc exact 16-bit landscape & lambda-ED audit tools.
- `ga_solver.py` — Procedural GA (tournament selection, elitism, single-point crossover at bit `m`, per-bit flip mutation).
- `aco_solver.py` — Procedural binary-slot ACO (16 pairs of bit weights `(weight_0, weight_1)`, Bernoulli sampling, uniform evaporation `(1 - rho)`, deposit `Q / (J + 1)`).
- `baselines.py` — Fixed default parameter baseline `theta = (0.5, 0.5, 0.5, 0.5)` and uniform random 16-bit search under the exact same evaluation budget.
- `plotting.py` — Generates all 5 figures (`fig1_convergence.png` through `fig5_bit_diagnostics.png`).
- `run_experiments.py` — Reproducible experiment runner (30 independent seeds, parameter sweeps, penalty-weight sensitivity, Wilcoxon statistical tests, CSV/JSON/figure exports, and `--demo` mode).
- `THEORY.md` — Complete mathematical formulation, data provenance, and analytical comparison.

## Libraries Used vs. Code Written From Scratch

- **Written entirely from scratch (no optimization libraries such as DEAP/Mealpy/PySwarms)**:
  - Binary decoding, 24-hour UC simulator, hard-constraint verifier, GA operators, ACO pheromone sampling/evaporation/deposit, random/default baselines, and experiment orchestration.
- **External libraries used only for standard array/stats/plotting support**:
  - Python standard library (`random`, `time`, `math`, `csv`, `json`) for seeded RNG and I/O.
  - `numpy` for array aggregation (mean, standard deviation, median across seeds).
  - `scipy.stats.wilcoxon` for paired non-parametric Wilcoxon signed-rank significance tests.
  - `matplotlib` for saving publication-quality PNG plots.

## How to Run & Reproduce Results

Tested on Python 3.10+ with `numpy`, `scipy`, and `matplotlib`.

1. **Full reproducible benchmark (30 seeds: `0, 1, ..., 29`, exact budget `30 x 30 = 900` evaluations):**
   ```bash
   python3 uc_ga_aco/run_experiments.py
   ```
   Outputs all tables (`main_summary.csv`, `per_seed_results.csv`, `param_study_ga.csv`, `param_study_aco.csv`, `penalty_sensitivity.csv`, `best_schedule_24h.csv`, `summary.json`) and all 5 figures to `uc_ga_aco/results/`.

2. **Interactive single-seed walkthrough (for PO5 demo video):**
   ```bash
   python3 uc_ga_aco/run_experiments.py --demo
   ```

## Random Seeds Used

- Main comparison (GA, ACO, Random): `SEEDS = [0, 1, 2, ..., 29]` (30 independent seeds via `random.Random(seed)`).
- GA mutation sweep (`p_mut in [0.01, 0.03, 0.0625, 0.125, 0.25, 0.40]`): `SEEDS = [0..29]`.
- ACO evaporation sweep (`rho in [0.05, 0.15, 0.30, 0.50, 0.70]`): `SEEDS = [0..29]`.
- Penalty-weight sensitivity study (4 regimes): `SEEDS = [0..19]` (20 seeds per regime).
