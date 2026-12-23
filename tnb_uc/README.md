# EEM349 Mini Project — Demand-Driven Parametric Generator Scheduling (GA vs. ACO)

Flat, procedural Python implementation (no classes, no third-party optimization libraries) comparing a **Genetic Algorithm (GA)** and **Ant Colony Optimization (ACO)** on a 10-generator, 24-hour demand-driven scheduling problem for a Malaysian District X / TNB sample grid node.

## Formulation Summary

- **Decision Variables (40-Bit Shared Encoding)**: 10 demand cut-in thresholds $\mathbf{b} = (b_1, \dots, b_{10}) \in [0, 1]^{10}$, each encoded as 4 MSB-first bits ($q_i = 8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0} \in \{0,\dots,15\}$, $b_i = q_i/15$, physical cut-in $D_{\mathrm{cut},i} = b_i \cdot 1500 = 100\,q_i\;\mathrm{MW}$). Search space $= 2^{40} \approx 1.10 \times 10^{12}$ states.
- **Level 1 — Singular Scheduling Equation (`uc_model.py :: schedule_equation`)**:
  $$S(\mathbf{b}, t) = \sum_{i=1}^{10} u\big(D(t) - D_{\mathrm{cut},i}\big)\,\big[P_{\min,i} + \alpha(t)(P_{\max,i} - P_{\min,i})\big]$$
  where $u(x) = 1$ if $x \ge 0$ else $0$ (Heaviside unit step) and $\alpha(t) \in [0,1]$ matches hourly demand $D(t)$.
- **Level 2 — Monolithic Daily Cost in RM (`uc_model.py :: total_cost_rm`)**:
  $$C_{\mathrm{RM}}(\mathbf{b}) = \sum_{t=1}^{24}\sum_{i=1}^{10}\Big[u_i(a_i + b_i^{\mathrm{fuel}}G_i + c_i G_i^2) + SU_i u_i(1-u_{i,t-1}) + \mathrm{VOM}_i G_i + \mathrm{Lab}_i u_i\Big] + C_{\mathrm{penalties}}$$
- **Data Sources**:
  - Thermal unit limits, quadratic fuel coefficients, startup costs, and 24-hour demand: Kazarlis et al. (1996), *IEEE Trans. Power Systems* 11(1):83–92 (reproduced in Vaisakh & Srinivas 2011 Table 2 and Sarjiya et al. 2015 Tables II–III).
  - Variable O&M (RM 10–15/MWh) and shift crew labour (RM 120–450/h ON): Peninsular Malaysia TNB / Suruhanjaya Tenaga utility-scale O&M proxy bands.

## File Guide & Execution Order

1. **`uc_model.py`** — Fixed data arrays, District X power factors ($DF = 1.170$, $LF = 75.28\%$, $UF = 90.25\%$), 40-bit decoder, Level-1 scheduling equation, and Level-2 RM cost function.
2. **Stage 1 (Manual Scenario Sweeps, no optimizer)**:
   ```bash
   python3 tnb_uc/sweep_scenarios.py
   ```
   Outputs `scenarios.csv`.
3. **Stage 2 (Single-Seed Audit, `seed = 0`, all 30 epochs printed + 6 standalone figures)**:
   ```bash
   python3 tnb_uc/run_single_seed.py
   python3 tnb_uc/plot_single_seed.py
   ```
   Outputs `single_seed.csv`, `single_seed_schedule_24h.csv`, `single_seed_summary.csv`, and `plot1`–`plot6`.
4. **Stage 3 (Full Rubric Suite: 20 Seeds `0..19` + Parameter Sweeps + 5 standalone figures)**:
   ```bash
   python3 tnb_uc/run_multi_seed.py
   python3 tnb_uc/plot_multi_seed.py
   ```
   Outputs `stage3_per_seed.csv`, `stage3_convergence.csv`, `stage3_param_ga.csv`, `stage3_param_aco.csv`, `stage3_best20_summary.csv`, and `stage3_plot1`–`stage3_plot5`.

## Reproducibility & Library Disclosure

- **Written completely from scratch**: binary decoder, 24-hour unit-step scheduler, monolithic RM cost function, truncation GA (keep top 10%, kill bottom 90%, single-point crossover, bit-flip mutation), bit-slot ACO (40 pairs of bit weights, evaporation $1-\rho$, top-10 deposit $Q/(C+1)$), random baseline, and experiment scripts.
- **External libraries used**: Python standard library (`random`, `csv`, `time`, `math`), `numpy` (mean/std across seeds), and `matplotlib` (plotting strictly from saved CSVs).
- **Random seeds**: `SEEDS = [0, 1, 2, ..., 19]` (20 independent seeds via `random.Random(seed)`), exact budget `100 × 30 = 3,000` evaluations per run across Random, GA, ACO, and all parameter sweeps.
