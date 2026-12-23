# EEM349 Computational Intelligence Mini Project
## Demand-Driven Parametric Generator Scheduling (GA vs. ACO) — Unified 2-Mode Suite

Single flat, procedural Python folder (`tnb_uc/`, zero custom classes, zero black-box optimization libraries) comparing a **Genetic Algorithm (GA)** and **Ant Colony Optimization (ACO)** across **two selectable modes** using the **exact same GA/ACO operators and 2-level Heaviside unit-step scheduling equation**:

1. **`--mode kazarlis` — Academic Theory Benchmark**: 10-unit Kazarlis et al. (1996) fleet (`1,662 MW`, `40-bit`, $2^{40}=1.10\times 10^{12}$, District X $DF=1.170, LF=75.28\%, UF=90.25\%$, budget `100 × 30 = 3,000` evals).
2. **`--mode gso` — Real Peninsular Malaysia National Grid (Malaysia-Only Data)**: 33 real Single Buyer TAAC 2024 power stations (`28,382.43 MW`, `132-bit`, $2^{132}=5.44\times 10^{39}$) + 31 real days of GSO Nov 2026 10-minute telemetry ($DF=1.189, LF=82.77\%, UF=76.27\%$, budget `100 × 50 = 5,000` evals).

---

## 1. Quick Start — One Codebase, Two Modes

```bash
# Mode 1: Academic Benchmark (Kazarlis 10-unit + District X) -> kazarlis_*.csv & kazarlis_*.png
python3 tnb_uc/sweep_scenarios.py --mode kazarlis
python3 tnb_uc/run_single_seed.py --mode kazarlis
python3 tnb_uc/plot_single_seed.py --mode kazarlis
python3 tnb_uc/run_multi_seed.py --mode kazarlis
python3 tnb_uc/plot_multi_seed.py --mode kazarlis

# Mode 2: Real Peninsular Malaysia Grid (33 GSO/TAAC stations + 31 real days) -> gso_*.csv & gso_*.png
python3 tnb_uc/sweep_scenarios.py --mode gso
python3 tnb_uc/run_single_seed.py --mode gso
python3 tnb_uc/plot_single_seed.py --mode gso
python3 tnb_uc/run_multi_seed.py --mode gso
python3 tnb_uc/plot_multi_seed.py --mode gso
```

---

## 2. Explicit 2-Level Mathematical Formulation (Shared Across Both Modes)

### 2.1 Shared 4-Bit-Per-Unit Binary Encoding
Each dispatchable station $i \in \{1,\dots,N\}$ ($N=10$ in `kazarlis`, $N=33$ in `gso`) is encoded by 4 MSB-first bits $(b_{i,3}, b_{i,2}, b_{i,1}, b_{i,0})$:

$$q_i = 8 b_{i,3} + 4 b_{i,2} + 2 b_{i,1} + 1 b_{i,0} \in \{0,\dots,15\}, \qquad b_i = \frac{q_i}{15} \in [0, 1]$$

- **`kazarlis` mode (40 bits)**: $D_{\mathrm{cut},i} = 1{,}500\,b_i = 100\,q_i\;\mathrm{[MW]}$ (`0..1,500 MW` in 100 MW steps).
- **`gso` mode (132 bits)**: $D_{\mathrm{cut},i} = 12{,}600 + 9{,}000\,b_i = 12{,}600 + 600\,q_i\;\mathrm{[MW]}$ (`12,600 MW` always-ON base-load to `21,600 MW` always-OFF cold standby, bracketing the entire 31-day real net demand `[12,698 .. 21,509 MW]`).

### 2.2 Level 1 — Heaviside Unit-Step Scheduling Equation (`uc_model.py :: schedule_equation`)
With standard electrical engineering **Heaviside unit step** $u(x) = 1$ if $x \geq 0$ else $0$ and net dispatchable demand $D_{\mathrm{net}}(t) = D(t) - P_{\mathrm{solar}}(t)$:

$$u_i(t) = u\!\big(D_{\mathrm{net}}(t) - D_{\mathrm{cut},i}\big), \qquad \alpha(t) = \mathrm{clip}\!\left(\frac{D_{\mathrm{net}}(t)-\sum_{i=1}^{N} u_i(t) P_{\min,i}}{\sum_{i=1}^{N} u_i(t)(P_{\max,i}-P_{\min,i})},\; 0,\; 1\right)$$

$$G_i(t) = u\!\big(D_{\mathrm{net}}(t) - D_{\mathrm{cut},i}\big)\cdot\Big[P_{\min,i} + \alpha(t)(P_{\max,i}-P_{\min,i})\Big], \qquad S(\mathbf{b}, t) = \sum_{i=1}^{N} G_i(t)\;[\mathrm{MW}]$$

### 2.3 Level 2 — Monolithic Daily Cost in RM (`uc_model.py :: total_cost_rm`)

$$C_{\mathrm{RM}}(\mathbf{b}) = \sum_{t=1}^{24}\sum_{i=1}^{N}\Big[\underbrace{u_i(t)\big(a_i + b_i^{\mathrm{fuel}}G_i(t) + c_i G_i(t)^2\big)}_{\text{Quadratic Fuel (RM)}} + \underbrace{SU_i\,u_i(t)(1-u_i(t-1))}_{\text{Startup (RM)}} + \underbrace{\mathrm{VOM}_i\,G_i(t)}_{\text{Variable Maint. (RM)}} + \underbrace{\mathrm{Lab}_i\,u_i(t)}_{\text{Shift Labour (RM)}}\Big] + C_{\mathrm{pen}}(\mathbf{b})$$

Guardrail penalties prevent blackouts, reserve violations ($<1.10\,D_{\mathrm{net}}$), overgeneration spill, wasted spinning capacity, and (in `gso` mode) excessive hydro drawdown above Malaysia's realistic daily reservoir cap (`18,000 MWh/day`). In `gso` mode, training evaluates the mean daily cost over the **2-day real boundary envelope** (`2026-11-08` Low Sun + `2026-11-12` Peak Thu), then validates the fixed learned equation **out-of-sample across all 31 real days (744 hours)**.

---

## 3. Data Sources & Official Malaysian References (Malaysia-Only Real Data)

### Mode 2 (`--mode gso`): 100% Malaysian Official Data & Regulatory Portals
| Dataset / Parameter | Official Malaysian Source | Direct URL |
|---|---|---|
| **33 Dispatchable Stations & 22 LSS Solar Parks** (`gso_power_stations_taac2024.csv`, `29,472.31 MW`) | Grid System Operator (GSO) Malaysia / Single Buyer TAAC 2024 (Revised Jan 2024) | https://www.gso.org.my/SystemData/PowerStation.aspx |
| **1-Month Real System Demand** (`SystemDemand(01-Nov-2026_to_01-Dec-2026).csv`, 4,439 × 10-min rows) | Grid System Operator (GSO) Malaysia — System Demand Telemetry | https://www.gso.org.my/SystemData/SystemDemand.aspx |
| **1-Month Real Fuel Generation Mix** (`gso_currentgen_1month.csv`, 4,462 × 10-min rows) | Grid System Operator (GSO) Malaysia — Current Generation Telemetry | https://www.gso.org.my/SystemData/CurrentGen.aspx |
| **RP4 (2025–2027) Approved Base Fuel Prices & Tariff** (`Coal ACP: USD 97/MT @ RM 4.307/USD`, `Gas T1: RM 35/mmBTU`, `Gas T2: RM 46/mmBTU`, `Base Gen: 32.42 sen/kWh`) | Single Buyer Malaysia & Suruhanjaya Tenaga (Energy Commission of Malaysia) | https://www.singlebuyer.com.my/ <br> https://www.st.gov.my/ |
| **Malaysian Thermal Efficiencies, Heat Rates, Coal Grade (`5,000–5,500 kcal/kg GAR`), & VOR Bands** | Suruhanjaya Tenaga — *Performance & Statistical Information on the Malaysian ESI* & *Peninsular Malaysia ESI Outlook*; Tenaga Nasional Berhad (TNB) | https://www.st.gov.my/en/resources/statistics-and-reports <br> https://myenergystats.st.gov.my <br> https://www.tnb.com.my/ |

### Mode 1 (`--mode kazarlis`) & Algorithmic Literature References
1. Kazarlis, S. A., Bakirtzis, A. G., & Petridis, V. (1996). *A genetic algorithm solution to the unit commitment problem*. IEEE Trans. Power Systems, 11(1), 83–92.
2. Vaisakh, K., & Srinivas, L. R. (2011). *Evolving ant colony optimization based unit commitment*. Applied Soft Computing, 11(2), 2863–2870. (`1-s2.0-S1568494610002966-main.pdf`, Tables 2 & 10)
3. Sarjiya, Mulyawan, A. B., & Sudiarso, A. (2015). *Unit commitment solution using genetic algorithm based on priority list approach*. JATIT, 72(3), 394–403. (`10Vol72No3.pdf`, Tables II–III)
4. Dorigo, M., & Di Caro, G. (1999). *The Ant Colony Optimization Meta-Heuristic*. (`dorigo99ant.pdf`)
5. Saleh, S. A. M. (2025). *EEM349 Evolutionary Computation: GA3 — Scheduling Resources Problem*. USM Lecture Slides. (`7_EEM349_Evolutionary computation GA3 3-3 v2.pdf`)
6. Sudhoff, S. D. (2007). *Canonical Genetic Algorithms* (`Lecture02.pdf`, Slide 9) & *Cutoff/Truncation Selection* (`lec_8 - GA.pdf`, Slide 33).

---

## 4. Verified Side-by-Side Comparison: Academic Theory vs. Real-Life Grid (20 Seeds Each)

| Metric | `--mode kazarlis` (Academic 10-Unit, 40-Bit, 3,000 Evals) | `--mode gso` (Real Malaysia 33-Station, 132-Bit, 5,000 Evals) |
|---|---|---|
| **Measured Grid Factors** | District X: $DF=1.170, LF=75.28\%, UF=90.25\%$ | Real GSO Nov 2026: $DF=1.189, LF=82.77\%, UF=76.27\%$ |
| **All-ON Baseline** | `RM 1,350.23k/day` (`10,078 MWh` waste) | `RM 136.32M/day` (`201.0 GWh` peak waste; 31d avg `143.36M`) |
| **Manual Merit Baseline** | `RM 1,073.34k/day` (`25 MW` reserve deficit) | `RM 96.80M/day` (31d avg `100.85M`, `31/31` zero blackout) |
| **Random Search (20-Seed Mean)** | `RM 1,090.67k ± 12.18k` (Best `1,066.01k`) | `RM 938.55M ± 170.35M` (Best `587.25M` — fails in $2^{132}$) |
| **Default GA (20-Seed Mean)** | $p_{\mathrm{mut}}=0.05$: `RM 1,048.22k ± 8.39k` (Best `1,035.10k`) | $p_{\mathrm{mut}}=0.025$: `RM 96.38M ± 1.68M` (Best `94.05M`) |
| **Default ACO (20-Seed Mean)** | $\rho=0.20$: `RM 1,044.71k ± 8.22k` (Best `1,034.61k`, wins 11/20) | $\rho=0.20$: `RM 95.58M ± 0.69M` (Best `94.41M`, **wins 14/20**) |
| **Tuned GA Parameter Optimum** | $p_{\mathrm{mut}}=0.10$: Mean **`RM 1,045.43k`** (Best `1,034.51k`) | $p_{\mathrm{mut}}=0.025$: Mean **`RM 96.38M`** (Best `94.05M`) |
| **Tuned ACO Parameter Optimum** | $\rho=0.20$: Mean **`RM 1,044.71k`** ($\rho=0.60$ Best `1,033.09k`) | **$\rho=0.40$: Mean `RM 94.45M` (Best `92.73M/day` — Overall Winner)** |
| **Real-World Generalization** | Single 24h benchmark day (−23.4% vs All-ON) | **31/31 days zero blackouts**; Best ACO 31d avg **`RM 99.42M/day`** (−30.7% vs All-ON, within **2.6%** of Actual GSO Est. Op `RM 96.86M/day`) |

### Key Algorithmic Finding & Limitations
- On the smaller **40-bit** Kazarlis benchmark, tuned GA (`RM 1,045.4k`) and ACO (`RM 1,044.7k`) perform almost identically. Scaling to **33 real Malaysian stations (`132 bits`)**, GA converges faster in the first 1,000 evaluations, but **ACO pulls decisively ahead** (`14/20` default wins, `2.45×` tighter variance, tuned $\rho=0.40$ saving **RM 1.93M/day ≈ RM 704M/year** over GA's best mean) because updating 132 bit-slot pheromones in parallel scales better than single-point crossover across 33 independent power plants.
- **Limitations vs. Commercial MILP (e.g., Single Buyer PLEXOS)**: Pure demand cut-in unit steps omit minimum up/down time locks, MW/h ramp limits, hot-vs-cold startup cooling curves, transmission power flows, and exact quadratic $\lambda$-dispatch, and stochastic metaheuristics provide no proven global optimality certificate.

---

## 5. Single-Folder File Inventory (`tnb_uc/`)

All code uses only Python 3 standard library (`argparse`, `collections`, `csv`, `datetime`, `os`, `random`, `time`), `numpy`, and `matplotlib`. All decoding, scheduling, cost, GA, and ACO routines are written from scratch.

- **6 Unified Python Scripts**: `uc_model.py`, `sweep_scenarios.py`, `run_single_seed.py`, `plot_single_seed.py`, `run_multi_seed.py`, `plot_multi_seed.py`
- **3 Raw Real GSO Datasets**: `gso_power_stations_taac2024.csv`, `SystemDemand(01-Nov-2026_to_01-Dec-2026).csv`, `gso_currentgen_1month.csv`
- **Mode 1 (`kazarlis`) Outputs**: `kazarlis_scenarios.csv`, `kazarlis_single_seed*.csv`, `kazarlis_stage3_*.csv`, `kazarlis_plot1..6.png`, `kazarlis_stage3_plot1..5.png` (11 verified PNGs)
- **Mode 2 (`gso`) Outputs**: `gso_scenarios.csv`, `gso_single_seed*.csv`, `gso_stage3_*.csv`, `gso_plot1..8.png`, `gso_stage3_plot1..5.png` (13 verified PNGs)
