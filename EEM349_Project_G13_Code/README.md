# EEM349 Computational Intelligence Mini Project
## Demand-Driven Parametric Generator Scheduling: GA vs. ACO

Procedural, from-scratch Python implementation comparing a Truncation **Genetic Algorithm (GA)** and Bit-Slot **Ant Colony Optimization (ACO)** on a parametric unit commitment problem under two selectable modes:

1. **`kazarlis` (Academic Benchmark)**: 10-unit Kazarlis et al. (1996) fleet (`1,662 MW`, `40-bit`, $2^{40} = 1.10 \times 10^{12}$, District X demand factors $DF = 1.170$, $LF = 75.28\%$, $UF = 90.25\%$).
2. **`gso` (Real Peninsular Malaysia National Grid)**: 33 dispatchable stations (`28,382.43 MW`, `132-bit`, $2^{132} = 5.44 \times 10^{39}$) and 22 LSS solar parks (`1,089.88 MW`) from Single Buyer TAAC 2024, evaluated against 31 days (`744 h`) of Grid System Operator (GSO) Nov 2026 telemetry ($DF = 1.189$, $LF = 82.77\%$, $UF = 76.27\%$).

---

## 1. Execution & Reproducibility

### Recommended Full Run (`--mode both`)
Running `--mode both` executes both the academic 10-unit benchmark and the real 33-station Peninsular Malaysia grid in a single command. Executing both modes together is recommended because the 40-bit benchmark alone shows near-parity between GA and ACO, whereas scaling to the 132-bit real national grid reveals the performance divergence between single-point GA crossover and parallel bit-slot ACO pheromone updates.

```bash
# Recommended: reproduce BOTH modes, all CSVs, and all standalone figures (50 seeds each)
python3 EEM349_Project_G13_Code/main.py --mode both

# Individual mode execution (default: --seeds 50):
python3 EEM349_Project_G13_Code/main.py --mode kazarlis            # 10-unit academic benchmark (~30 s on 12 cores)
python3 EEM349_Project_G13_Code/main.py --mode gso                 # 33-station Malaysia grid (~4.5 min on 12 cores)

# Fast verification or plot-only regeneration from saved CSVs:
python3 EEM349_Project_G13_Code/main.py --mode both --seeds 1      # 1-seed smoke test (~8 s)
python3 EEM349_Project_G13_Code/main.py --mode both --plot-only    # Re-render all PNGs from CSVs (~5 s)
```

### Exact Reproducibility Settings
- **Random Seeds**: Deterministic integer seeds `0, 1, ..., 49` (`n = 50` independent runs per algorithm and per sweep point), instantiated via isolated `random.Random(seed)` objects inside each worker. Results are bit-for-bit identical between serial execution and multi-core execution across Linux, Windows, and macOS.
- **Evaluation Budget**: `POP_SIZE = 100`, `EPOCHS = 50` (50 generations = 50 cull/deposit cycles) $\implies$ **`5,000` fitness evaluations** per run for Random, GA, and ACO in both modes.
- **Symmetric Selection Pressure (`20%` vs. `20%`)**:
  - **GA (`algorithms.py`)**: `GA_KILL_FRAC = 0.80` (`GA_KEEP_TOP = 20` survivors retained per generation), `P_CROSSOVER = 0.85`, tuned defaults `GA_PMUT = {"kazarlis": 0.10, "gso": 0.025}`, sweep `GA_PMUT_SWEEP = {"kazarlis": (0.005, 0.020, 0.050, 0.100, 0.200), "gso": (0.005, 0.015, 0.025, 0.050, 0.100)}`.
  - **ACO (`algorithms.py`)**: `ACO_ELITE_FRAC = 0.20` (`ACO_ELITE_TOP = 20` elite ants deposit per epoch), `TAU_MIN = 0.05`, `ACO_Q_DEPOSIT = {"kazarlis": 1e6, "gso": 1e8}`, tuned defaults `ACO_RHO = {"kazarlis": 0.20, "gso": 0.60}`, sweep `ACO_RHO_SWEEP = (0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0)`.
- **Dependencies**: Python 3 standard library (`argparse`, `concurrent.futures`, `csv`, `dataclasses`, `math`, `os`, `random`, `time`), `pandas` (Mode B CSV loading only), `numpy` and `matplotlib` (plotting only). No external metaheuristic libraries are used.

---

## 2. Software Architecture & Design Rationale (`EEM349_Project_G13_Code/`)

The codebase is organized into seven single-responsibility, C-style procedural modules inside one flat folder with strictly acyclic imports:

```
                         main.py  (CLI mode selector & pipeline runner)
       ┌────────────┬────────────┼────────────┬────────────┬──────────┐
       ▼            ▼            ▼            ▼            ▼          ▼
 model_kazarlis.py  model_gso.py  algorithms.py  sweep.py   plots.py
 (10-unit data;     (3 GSO CSVs   (Random/GA/    (baselines (0 local
  imports only       + RP4 rates;  ACO; imports   & pool;    imports;
  uc_model)          imports only  only uc_model) uc_model,  reads CSVs)
                     uc_model)                    model_gso,
                                                  algorithms)
       └────────────┴────────────┴────────────┘
                                 ▼
                           uc_model.py
          (shared structs + Level-1 schedule + Level-2 cost;
           0 local imports, pure stdlib, zero pandas)
```

| Module | Contents & Architectural Rationale | Local Imports |
|---|---|---|
| `uc_model.py` | Immutable data structs (`Generator`, `DayProfile`, `GridModel`), 4-bit threshold mapping (`cut_in_thresholds_from_integers`, `cut_in_thresholds_from_fractions`), and explicit separated Level-1 (`compute_daily_schedule`) and Level-2 (`compute_daily_cost_rm`) functions composed by `simulate_day`. Contains zero dataset constants and zero `pandas` I/O so the shared physical power-system equations can be audited independently. | None |
| `model_kazarlis.py` | Mode A academic benchmark data table (`KAZARLIS_GENERATOR_TABLE`, `KAZARLIS_HOURLY_DEMAND_MW`, `DISTRICT_X_SECTOR_PEAKS_MW`) and `load_kazarlis_grid()`. Separating Mode A from Mode B allows independent verification of every Kazarlis (1996) parameter on a single screen. | `uc_model` |
| `model_gso.py` | Mode B Peninsular Malaysia grid loader (`load_gso_grid()`), Malaysian RP4 tariff constants, `MALAYSIA_PLANT_CLASS_PARAMETERS`, station classification/shortening helpers, 3 local GSO CSV paths, and `actual_gso_operating_cost_rm()`. Isolates all `pandas` ingestion and Malaysia-specific tariffs in one module. | `uc_model` |
| `algorithms.py` | Top-of-file global constants (C `#define` style, zero configuration classes) and plain C-style `run_random`, `run_ga`, `run_aco`. Separating algorithm operators from experimental orchestration guarantees identical fitness calls and zero hidden state between GA, ACO, and Random. | `uc_model` |
| `sweep.py` | Plain C-style manual baseline builder (`get_manual_baseline`), fleet audit, manual scenario sweeps, cross-OS multi-core `ProcessPoolExecutor` workers (`init_worker`, `execute_worker_job`), multi-seed execution (`run_multi_seed`), unified parallel parameter sweeps with live `as_completed` progress/ETA (`run_param_sweeps`), and CSV export. | `uc_model`, `model_gso`, `algorithms` |
| `plots.py` | Pure visualization module (`SOURCE_FOOTERS` + standalone figure functions called by `plot_all()`). Reading strictly from exported CSVs decouples figure generation from optimization, enabling instant re-plotting (`--plot-only`) and full numerical auditability. | None |
| `main.py` | Single entry point exposing `--mode`, `--seeds`, and `--plot-only`. | All six modules |

---

## 3. Mathematical Formulation & Bitwise Implementation

### 3.1 Direct 4-Bit Integer Encoding & Quantization Window
Instead of optimizing a static $N \times 24$ binary timetable (`240` bits for 10 units; `792` bits for 33 stations), both optimizers search a compact vector of $N$ 4-bit unsigned integers $q_i \in \{\texttt{0b0000},\dots,\texttt{0b1111}\} = \{0,\dots,15\}$ (equivalent to C `uint8_t pop[POP_SIZE][N]`):

$$b_i = \frac{q_i}{15} \in [0, 1], \qquad D_{\mathrm{cut},i} = D_{\mathrm{base}} + \Delta D \cdot q_i = D_{\mathrm{base}} + D_{\mathrm{span}} \cdot b_i \;\;[\mathrm{MW}]$$

- **`kazarlis` (`40` bits)**: $D_{\mathrm{base}} = 0\;\mathrm{MW}$, $D_{\mathrm{span}} = 1{,}500\;\mathrm{MW}$, $\Delta D = 100\;\mathrm{MW}$ $\implies D_{\mathrm{cut},i} = 100\,q_i \in [0, 1{,}500]\;\mathrm{MW}$.
- **`gso` (`132` bits)**: Derived dynamically from the 31-day hourly net demand bounds (`12,697.8 MW` min, `21,509.3 MW` max) floored/ceiled to `100 MW`:
  $$D_{\mathrm{base}} = 12{,}600\;\mathrm{MW}, \quad D_{\mathrm{top}} = 21{,}600\;\mathrm{MW}, \quad D_{\mathrm{span}} = 9{,}000\;\mathrm{MW}, \quad \Delta D = \frac{9{,}000}{15} = 600\;\mathrm{MW}$$
  Offset scaling avoids wasting 9 of 16 binary codes below Peninsular Malaysia's minimum night load (`12,698 MW`) and improves threshold resolution by `2.4×` (`600 MW` vs. `1,440 MW`), making `q = 0` always-ON baseload, `q = 1..14` active diurnal cut-ins, and `q = 15` (`21,600 MW`) always-OFF cold standby.

### 3.2 Native Bitwise Operators & Parallel Complexity (`algorithms.py`, `sweep.py`)
Representing each gene directly as an integer in `0..15` eliminates intermediate bit-list allocation and encode/decode overhead ($O(1)$ bitwise operations per gene; $O(E \cdot P \cdot T \cdot N)$ total evaluation complexity dominated by the 24-hour dispatch loop):
- **GA Parent Selection**: `p1, p2 = rng.sample(survivors, 2)` enforces distinct parents (prevents self-mating).
- **GA Single-Point Bitmask Crossover**: At bit cut `bit_cut = 4 * idx + offset`:
  `lo_mask = (1 << (4 - offset)) - 1`, `hi_mask = 0b1111 ^ lo_mask`, `mid = (p1[idx] & hi_mask) | (p2[idx] & lo_mask)`.
- **GA Mutation**: Direct XOR bit flip `child[i] ^= (1 << bit)` for `bit in 0..3`.
- **ACO Sampling & Deposit**: Bitwise construction `word |= (1 << bit)` from slot probability $w_{1,i,k}/(w_{0,i,k}+w_{1,i,k})$; evaporation $w \leftarrow \max(\tau_{\min}, (1-\rho)w)$; elite deposit $Q/(C_{\mathrm{RM}}+1)$ selected via `(word >> bit) & 1`.
- **Cross-OS Parallelism**: `MAX_WORKERS = min(CPU_COUNT, 61)` on Windows (`WaitForMultipleObjects` ceiling) and `CPU_COUNT` on Linux/macOS. `GridModel` is serialized once per worker via `initializer=init_worker`.

### 3.3 Level 1 — Closed-Form Heaviside Scheduling & Headroom Throttle (`uc_model.py :: compute_daily_schedule`)
With Heaviside unit step $u(x) = 1$ for $x \ge 0$ else $0$ and net dispatchable demand $D_{\mathrm{net}}(t) = D(t) - P_{\mathrm{solar}}(t)$:

$$u_i(t) = u\!\big(D_{\mathrm{net}}(t) - D_{\mathrm{cut},i}\big), \qquad \alpha(t) = \mathrm{clip}\!\left(\frac{D_{\mathrm{net}}(t)-\sum_{i=1}^{N} u_i(t) P_{\min,i}}{\sum_{i=1}^{N} u_i(t)(P_{\max,i}-P_{\min,i})},\; 0,\; 1\right)$$

$$G_i(t) = u_i(t)\cdot\Big[P_{\min,i} + \alpha(t)(P_{\max,i}-P_{\min,i})\Big], \qquad S(\mathbf{b}, t) = \sum_{i=1}^{N} G_i(t)\;[\mathrm{MW}]$$

At any hour $t$, $\alpha(t) \in [0, 1]$ is a single fleet-wide online headroom throttle shared by all committed units, guaranteeing $\sum_i G_i(t) = D_{\mathrm{net}}(t)$ in $O(N)$ closed form whenever $\sum u_i P_{\min,i} \le D_{\mathrm{net}}(t) \le \sum u_i P_{\max,i}$.

### 3.4 Level 2 — Monolithic Daily Cost in RM (`uc_model.py :: compute_daily_cost_rm`)

$$C_{\mathrm{RM}}(\mathbf{b}) = \sum_{t=1}^{24}\sum_{i=1}^{N}\Big[u_i(t)\big(a_i + b_i^{\mathrm{fuel}}G_i(t) + c_i G_i(t)^2\big) + SU_i\,u_i(t)(1-u_i(t-1)) + \mathrm{VOM}_i\,G_i(t) + \mathrm{Lab}_i\,u_i(t)\Big] + C_{\mathrm{pen}}(\mathbf{b})$$

Guardrail penalties enforce zero unmet demand (`Unmet`), `10%` N-1 spinning reserve (`ResDef`), zero overgeneration spill (`Spill`), reduced wasted spinning capacity (`Waste`), and in `gso` mode an `18,000 MWh/day` daily hydro energy cap (`E_hydro`). In `gso` mode, offline optimization minimizes the mean daily cost over the 2-day real boundary envelope (`2026-11-08` Low Sun and `2026-11-12` Peak Thu), and the resulting fixed threshold vector $\mathbf{q}^*$ is evaluated deterministically out-of-sample across all 31 real days (`744 h`).

### 3.5 Complete Nomenclature, Code Locations & Coefficient Provenance

| Symbol | Physical Meaning | Unit | Code Location & Variable | Primary Source / Derivation |
|---|---|---|---|---|
| $b_{i,3..0}$ | 4-bit binary gene for station $i$ (MSB to LSB) | `{0, 1}` | `algorithms.py` (`chromosome[i]` bits `3..0`) | Shared 4-bit parametric encoding |
| $q_i$ | 4-bit integer threshold index ($8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}$) | `0..15` | `algorithms.py` / `uc_model.py` (`q_values[i]`) | Direct unsigned 4-bit integer gene |
| $D_{\mathrm{cut},i}$ | Cut-in demand threshold ($D_{\mathrm{base}} + \Delta D \cdot q_i$) | MW | `uc_model.py` (`cut_in_thresholds_mw[i]`) | Mode A: `100*q_i`; Mode B: `12,600 + 600*q_i` |
| $D(t),\,D_{\mathrm{net}}(t)$ | Hourly gross demand (Mode A) or gross minus solar PV (Mode B) | MW | `model_kazarlis.py` / `model_gso.py` (`net_demand_mw`) | Kazarlis (1996) / GSO `SystemDemand` & `CurrentGen` CSVs |
| $u(\cdot),\,u_i(t)$ | Heaviside unit step (`1` if $D_{\mathrm{net}}(t) \ge D_{\mathrm{cut},i}$, else `0`) | `{0, 1}` | `uc_model.py` (`commitment_matrix[hour][i]`) | Level-1 rule (`compute_daily_schedule`) |
| $P_{\min,i},\,P_{\max,i}$ | Minimum stable generation & rated capacity of unit $i$ | MW | `model_kazarlis.py` / `model_gso.py` (`min_power_mw`, `max_power_mw`) | Vaisakh & Srinivas (2011) Table 2; GSO TAAC 2024 CSV + ST ESI $P_{\min}$ fractions |
| $\alpha(t)$ | Fleet-wide online headroom throttle at hour $t$ | `[0, 1]` | `uc_model.py` (`hourly_alpha[hour]`) | Closed-form power-balance throttle (`compute_daily_schedule`) |
| $G_i(t)$ | Dispatched power output of generator $i$ at hour $t$ | MW | `uc_model.py` (`dispatch_matrix[hour][i]`) | $u_i(t)[P_{\min,i} + \alpha(t)(P_{\max,i} - P_{\min,i})]$ |
| $S(\mathbf{b}, t)$ | Total fleet power supplied at hour $t$ ($\sum_i G_i(t)$) | MW | `uc_model.py` (`hourly_supply_mw[hour]`) | Level-1 fleet output sum |
| $a_i$ | Fixed no-load fuel cost while generator $i$ is synchronized | RM/h | `model_kazarlis.py` / `model_gso.py` (`fuel_no_load_rm_per_hour`) | Vaisakh (2011) Eq. (1) & Table 2; Sarjiya (2015) Eq. (2); Mode B: ST/TNB class rate $\times P_{\max}$ |
| $b_i^{\mathrm{fuel}}$ | Linear fuel cost rate (heat rate $\times$ fuel price) | RM/MWh | `model_kazarlis.py` / `model_gso.py` (`fuel_linear_rm_per_mwh`) | Vaisakh (2011) Table 2; Mode B: ST heat rate $\times$ Single Buyer RP4 coal/gas price |
| $c_i$ | Quadratic thermal fuel-curve curvature coefficient | RM/(MW²·h) | `model_kazarlis.py` / `model_gso.py` (`fuel_quadratic_rm_per_mw2_hour`) | Mode A: verbatim from Vaisakh (2011) Table 2 & Sarjiya (2015) Table II; Mode B: thermal convexity proxy `0.004 * b_fuel / P_max` (`0` for Hydro) |
| $\mathrm{VOM}_i$ | Variable operations & maintenance cost | RM/MWh | `model_kazarlis.py` / `model_gso.py` (`variable_maintenance_rm_per_mwh`) | ST Malaysian ESI & TNB thermal/hydro O&M proxies (`st.gov.my`) |
| $\mathrm{Lab}_i$ | Active shift crew labour cost per online hour | RM/h | `model_kazarlis.py` / `model_gso.py` (`labour_cost_rm_per_hour`) | ST Malaysian ESI & TNB shift-crew proxies (`st.gov.my`) |
| $\mathrm{SU}_i$ | Startup cost incurred on OFF $\to$ ON transitions | RM/start | `model_kazarlis.py` / `model_gso.py` (`startup_cost_rm`) | Mode A: Vaisakh (2011) Table 2 hot-start cost; Mode B: class rate $\times P_{\max}$ |
| $u_i(t)(1-u_i(t-1))$ | Binary startup transition trigger (`1` only when OFF $\to$ ON) | `{0, 1}` | `uc_model.py` (`previous_hour_commitment[i] == 0`) | Vaisakh & Srinivas (2011) Eq. (1) |
| $\mathrm{Unmet}$ | Total 24h energy shortfall when $S(t) < D_{\mathrm{net}}(t)$ | MWh/d | `uc_model.py` (`unmet_demand_mwh`) | Blackout penalty (`5,000` Mode A; `50,000` RM/MWh Mode B) |
| $\mathrm{ResDef}$ | Total 24h capacity deficit below $1.10 \times D_{\mathrm{net}}(t)$ | MWh/d | `uc_model.py` (`reserve_deficit_mwh`) | 10% N-1 spinning reserve (Vaisakh Eq. (3); `1,500` / `10,000` RM/MWh) |
| $\mathrm{Waste}$ | Total 24h excess online capacity above $1.10 \times D_{\mathrm{net}}(t)$ | MWh/d | `uc_model.py` (`wasted_capacity_mwh`) | Over-commitment penalty (`25` / `50` RM/MWh) |
| $\mathrm{Spill}$ | Total 24h overgeneration when $\sum u_i P_{\min,i} > D_{\mathrm{net}}(t)$ | MWh/d | `uc_model.py` (`overgeneration_spill_mwh`) | Minimum-load spill penalty (`2,000` / `20,000` RM/MWh) |
| $E_{\mathrm{hydro}}$ | Daily total hydro energy dispatched (Mode B cap `18,000 MWh/d`) | MWh/d | `uc_model.py` (`hydro_energy_mwh`) | Peninsular Malaysia reservoir energy cap (`2,000` RM/MWh excess) |

---

## 4. Supporting Data Files & Official Sources

### Local Raw Datasets (`EEM349_Project_G13_Code/`, Malaysia-Only)
1. **`gso_power_stations_taac2024.csv`**: 55 Peninsular Malaysia power stations (`33` dispatchable `28,382.43 MW`, `22` LSS solar `1,089.88 MW`). Source: GSO Malaysia / Single Buyer TAAC 2024 — https://www.gso.org.my/SystemData/PowerStation.aspx
2. **`SystemDemand(01-Nov-2026_to_01-Dec-2026).csv`**: `4,439` 10-minute Peninsular Malaysia demand records (`31` days). Source: GSO Malaysia — https://www.gso.org.my/SystemData/SystemDemand.aspx
3. **`gso_currentgen_1month.csv`**: `4,462` 10-minute fuel generation mix records (`Coal, Gas, CoGen, Oil, Hydro, Solar`). Source: GSO Malaysia — https://www.gso.org.my/SystemData/CurrentGen.aspx

### Regulatory Tariffs & Plant-Class Parameters (Malaysia-Only)
- **RP4 (2025–2027) Regulated Fuel Tariffs**: Coal ACP `USD 97.00/MT @ RM 4.307/USD` (`5,500 kcal/kg GAR` = `RM 19.14/mmBTU`), Natural Gas Tier 1 `RM 35.00/mmBTU`, Tier 2 `RM 46.00/mmBTU`, RP4 Base Generation Charge `32.42 sen/kWh`. Sources: Single Buyer Malaysia (https://www.singlebuyer.com.my/) and Suruhanjaya Tenaga (https://www.st.gov.my/).
- **Malaysian Thermal Efficiencies, Heat Rates & O&M Proxies** (`MALAYSIA_PLANT_CLASS_PARAMETERS` in `model_gso.py`): Suruhanjaya Tenaga *Performance & Statistical Information on the Malaysian ESI* (https://www.st.gov.my/en/resources/statistics-and-reports, https://myenergystats.st.gov.my) and Tenaga Nasional Berhad (https://www.tnb.com.my/).

### Academic & Algorithmic References
1. Kazarlis, S. A., Bakirtzis, A. G., & Petridis, V. (1996). *A genetic algorithm solution to the unit commitment problem*. IEEE Trans. Power Systems, 11(1), 83–92.
2. Vaisakh, K., & Srinivas, L. R. (2011). *Evolving ant colony optimization based unit commitment*. Applied Soft Computing, 11(2), 2863–2870.
3. Sarjiya, Mulyawan, A. B., & Sudiarso, A. (2015). *Unit commitment solution using genetic algorithm based on priority list approach*. JATIT, 72(3), 394–403.
4. Dorigo, M., & Di Caro, G. (1999). *The Ant Colony Optimization Meta-Heuristic*.
5. Saleh, S. A. M. (2025). *EEM349 Evolutionary Computation: GA3 — Scheduling Resources Problem*. USM Lecture Slides.
6. Sudhoff, S. D. (2007). *Canonical Genetic Algorithms* & *Truncation Selection*.

---

## 5. Verified 50-Seed Benchmark Results (`5,000` Evaluations, `20%` vs. `20%`)

| Metric | `--mode kazarlis` (`10` Units, `40` Bits, `50` Seeds) | `--mode gso` (`33` Real Stations, `132` Bits, `50` Seeds) |
|---|---|---|
| **Measured Grid Factors** | $DF=1.170,\; LF=75.28\%,\; UF=90.25\%$ | $DF=1.189,\; LF=82.77\%$ (Peak $86.82\%$), $UF=76.27\%$ |
| **All-ON Baseline** | `RM 1,350.23k/d` (`10,078 MWh` waste) | `RM 136.32M/d` (Peak `150.00M`, `201.0 GWh` waste; 31d avg `143.36M`) |
| **Manual Merit Baseline** | `RM 1,073.34k/d` (`1,847 MWh` waste, `25 MW` res. def.) | `RM 96.80M/d` (Peak `103.61M`, `23.2 GWh` waste; 31d avg `100.85M`) |
| **Random (50-Seed Mean ± Std)** | `RM 1,085.91k ± 11.15k` (Best `1,059.09k`) | `RM 912.36M ± 184.91M` (Best `473.72M` — infeasible in $2^{132}$) |
| **GA (50-Seed Mean ± Std)** | $p_{\mathrm{mut}}=0.10$: `RM 1,040.44k ± 5.45k` (Best **`1,032.66k`**) | $p_{\mathrm{mut}}=0.025$: `RM 96.64M ± 1.32M` (Best `94.64M`) |
| **ACO (50-Seed Mean ± Std)** | $\rho=0.20$: `RM 1,040.42k ± 5.95k` (Best `1,032.75k`) | $\rho=0.60$: **`RM 94.40M ± 0.73M`** (Best **`92.83M`**, Worst `96.26M`) |
| **Head-to-Head Wins** | **GA `28/50`** vs. ACO `22/50` (mean gap `0.001%`) | **ACO `47/50`** vs. GA `3/50` (`50/50` ACO seeds beat Manual) |
| **Parameter Sweep Optima** | GA $p_{\mathrm{mut}}=0.10$ (`1,040.44k`); ACO $\rho=0.20$ (`1,040.42k`) | GA $p_{\mathrm{mut}}=0.025$ (`96.64M`); ACO $\rho=0.60$ (`94.40M`) |
| **Best-of-50 Validation** | Waste cut **−83.7%** (`10,078 -> 1,644 MWh`); mean $\alpha$ raised `56.4% -> 79.9%` | Peak waste cut **−95.0%** (`201.0 -> 10.0 GWh`); Best ACO **31/31 zero-blackout days**, 31d avg total `RM 98.76M/d` (operating `RM 96.62M/d` vs. Actual GSO est. `RM 96.86M/d`, **0.25%** gap); mean $\alpha$ raised `44.9% -> 82.5%` |

### Key Findings & Model Limitations
- **Scaling Behavior**: On the 40-bit academic benchmark, tuned GA and ACO converge to nearly identical means (`RM 1,040.44k` vs. `1,040.42k`), with GA winning `28/50` seeds and exhibiting slightly lower variance. Scaling to 132 real station bits reverses the ranking decisively: ACO wins `47/50` seeds with `1.8×` lower variance and `RM 2.24M/day` lower mean cost because parallel per-bit pheromone updates exploit the separable per-station threshold structure more efficiently than single-point crossover.
- **Limitations vs. Commercial MILP (e.g., Single Buyer PLEXOS)**: Demand-threshold unit steps and equal-percentage headroom throttling $\alpha(t)$ omit inter-hour thermal minimum up/down locks, MW/h ramp limits, hot-vs-cold startup cooling curves, transmission constraints, and exact $\lambda$-iteration economic dispatch; metaheuristics provide no proven global optimality certificate.

---

## 6. Generated Output Files (`EEM349_Project_G13_Code/`)

- **CSV Outputs (`{kazarlis_, gso_}`)**: `scenarios.csv`, `per_seed.csv`, `convergence.csv`, `param_ga.csv`, `param_aco.csv`, `best_summary.csv`, `best_schedule_24h.csv`, and `gso_best_31days.csv`.
- **Standalone Figures**:
  - `kazarlis_fig1..fig5`, `fig5b_alpha_dispatch`, `fig6..fig8`, `fig9_equations_and_definitions`, `fig9b_chromosomes` (11 PNGs)
  - `gso_fig1..fig5`, `fig5b_alpha_dispatch`, `fig6..fig8`, `fig9_equations_and_definitions`, `fig9b_chromosomes`, `fig10..fig11` (13 PNGs)
