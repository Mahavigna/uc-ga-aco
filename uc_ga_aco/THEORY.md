# Mathematical Theory & Algorithm Design: Parametric Priority-Rule Unit Commitment (GA vs. ACO)

This document lays out the exact mathematical specification, encoding/decoding equations, deterministic 24-hour simulator mechanics, and algorithmic mechanics for comparing a **Genetic Algorithm (GA)** and **Ant Colony Optimization (ACO)** on a 10-generator thermal Unit Commitment (UC) problem for EEM349 (Computational Intelligence).

---

## 1. Why Parametric Priority-Rule Encoding? (Dimensionality & Feasibility Compression)

A standard 10-generator, 24-hour binary Unit Commitment formulation optimizes $G \times T = 10 \times 24 = 240$ raw hourly commitment bits $u_{g,t} \in \{0,1\}$, spanning $2^{240} \approx 1.77 \times 10^{72}$ schedules. Naive bit-level GA crossover or unguided ACO sampling over 240 independent switches violates minimum up/down time locks ($MUT_g, MDT_g$) and hourly spinning reserve constraints on virtually every candidate—forcing heavy ad-hoc repair heuristics or drowning the objective in violation penalties (as confirmed both in Sarjiya et al., 2015, *JATIT* 72(3), and in our initial 240-bit prototype `dummy.py`, where ACO stalled near ~820,000 RM against Random's ~835,000 RM).

Instead, both GA and ACO optimize a **compact 16-bit parameter vector** encoding 4 dimensionless priority-rule weights:

$$\boldsymbol{\theta} = (\theta_1, \theta_2, \theta_3, \theta_4) \in [0, 1]^4$$

This compresses the search space from $2^{240}$ raw switches to $2^{16} = 65{,}536$ structured dispatching policies while delegating hourly commitment locks, spinning reserve satisfaction, and merit-order MW allocation to a fast, deterministic 24-hour simulator.

---

## 2. Shared 16-Bit Binary Encoding & Explicit Decoding Formula

Both GA chromosomes and ACO ant samples share the **exact same 16-bit vector** $\mathbf{b} = (b_0, b_1, \dots, b_{15}) \in \{0, 1\}^{16}$, partitioned into four contiguous 4-bit MSB-first slices:

- $\theta_1 \leftarrow (b_0, b_1, b_2, b_3)$
- $\theta_2 \leftarrow (b_4, b_5, b_6, b_7)$
- $\theta_3 \leftarrow (b_8, b_9, b_{10}, b_{11})$
- $\theta_4 \leftarrow (b_{12}, b_{13}, b_{14}, b_{15})$

For each weight $k \in \{1, 2, 3, 4\}$ with 4-bit slice $(b_{k,3}, b_{k,2}, b_{k,1}, b_{k,0})$ (MSB to LSB), the explicit unsigned 4-bit decoding formula (matching canonical binary-to-real decoding $x = x_{\min} + \frac{x_{\max}-x_{\min}}{2^l-1}\sum_{i=0}^{l-1} b_i 2^i$ with $x_{\min}=0, x_{\max}=1, l=4$) is:

$$q_k = 8 b_{k,3} + 4 b_{k,2} + 2 b_{k,1} + 1 b_{k,0} \in \{0, 1, \dots, 15\}$$

$$\theta_k = \frac{q_k}{15} \in \left\{0, \frac{1}{15}, \frac{2}{15}, \dots, 1\right\} \subset [0, 1]$$

Resolution per weight is $\Delta \theta = 1/15 \approx 0.0667$, and total discrete states are $16^4 = 2^{16} = 65{,}536$.

---

## 3. Benchmark Dataset Provenance (Kazarlis 1996 10-Unit System)

All 10 thermal generator parameters and the 24-hour load curve are taken directly from the standard Kazarlis, Bakirtzis & Petridis (1996) 10-unit benchmark, reproduced in two workspace reference papers:
- **Vaisakh & Srinivas (2011)**, *Applied Soft Computing* 11, pp. 2863–2870, Table 2 (`1-s2.0-S1568494610002966-main.pdf`). *(Note: their Table 2 prints a typo `0` for Unit 7's cold-start hours; the true value is `2`.)*
- **Sarjiya, Mulyawan & Sudiarso (2015)**, *JATIT* 72(3), pp. 394–403, Tables II–III (`10Vol72No3.pdf`). *(Note: their Table II column headers swap $a$ and $c$ units, whereas the numerical entries follow $a_g + b_g P + c_g P^2$.)*

### 3.1 Generator Fleet Data & Equal-Wear Class Targets

Monetary coefficients are interpreted in RM (1:1 numerical adoption from the published benchmark) using the single hot-start tier $SU_g$:

| Unit | Class | $P_{\min}$ (MW) | $P_{\max}$ (MW) | $a_g$ (RM/h) | $b_g$ (RM/MWh) | $c_g$ (RM/MW$^2$h) | $SU_g$ (RM) | $MUT_g / MDT_g$ (h) | Init Streak (h) | $r_g^{\text{target}}$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 | Base-load | 150 | 455 | 1000 | 16.19 | 0.00048 | 4500 | 8 / 8 | +8 | 1.00 |
| G2 | Base-load | 150 | 455 | 970 | 17.26 | 0.00031 | 5000 | 8 / 8 | +8 | 1.00 |
| G3 | Mid-merit | 20 | 130 | 700 | 16.60 | 0.00200 | 550 | 5 / 5 | -5 | 0.75 |
| G4 | Mid-merit | 20 | 130 | 680 | 16.50 | 0.00211 | 560 | 5 / 5 | -5 | 0.75 |
| G5 | Mid-merit | 25 | 162 | 450 | 19.70 | 0.00398 | 900 | 6 / 6 | -6 | 0.75 |
| G6 | Shoulder | 20 | 80 | 370 | 22.26 | 0.00712 | 170 | 3 / 3 | -3 | 0.40 |
| G7 | Shoulder | 25 | 85 | 480 | 27.74 | 0.00079 | 260 | 3 / 3 | -3 | 0.40 |
| G8 | Peaker | 10 | 55 | 660 | 25.92 | 0.00413 | 30 | 1 / 1 | -1 | 0.25 |
| G9 | Peaker | 10 | 55 | 665 | 27.27 | 0.00222 | 30 | 1 / 1 | -1 | 0.25 |
| G10 | Peaker | 10 | 55 | 670 | 27.79 | 0.00173 | 30 | 1 / 1 | -1 | 0.25 |

- **Total installed capacity**: $\sum_{g=1}^{10} P_{\max,g} = 1{,}662\text{ MW}$; **total minimum output**: $\sum_{g=1}^{10} P_{\min,g} = 440\text{ MW} < \min_t D_t = 700\text{ MW}$ (hence minimum-output over-generation is mathematically impossible for any unit subset).
- **24-hour demand $D_t$ (MW)**:
  `[700, 750, 850, 950, 1000, 1100, 1150, 1200, 1300, 1400, 1450, 1500, 1400, 1300, 1200, 1050, 1000, 1100, 1200, 1400, 1300, 1100, 900, 800]`
- **Spinning reserve**: $R_t = 0.10 D_t$, so required online capacity is $D_t^{\text{req}} = 1.10 D_t$. At peak hour $t=12$, $D_{12}^{\text{req}} = 1{,}650\text{ MW}$ (99.3% of total installed capacity $1{,}662\text{ MW}$, requiring all 10 units online).
- **Why the Hour-20 Unit-5 Bottleneck makes this problem non-trivial**: During the afternoon trough ($t=16, 17$; $D_t^{\text{req}} = 1{,}155, 1{,}100\text{ MW}$), units G1–G4 alone provide $1{,}170\text{ MW}$. Any myopic greedy rule (including default $\boldsymbol{\theta} = (0.5, 0.5, 0.5, 0.5)$ and pure fuel ranking $(1, 0, 0, 0)$) turns G5 ($162\text{ MW}, MDT_5 = 6\text{ h}$) OFF at $t=16$. That locks G5 OFF through $t=21$, causing a **$40\text{ MW}$ spinning-reserve shortfall** at the evening peak $t=20$ ($D_{20}^{\text{req}} = 1{,}540\text{ MW}$ vs. remaining 9-unit sum $1{,}500\text{ MW}$)! Only policies with properly balanced persistence ($\theta_3$) and duty-cycle feedback ($\theta_4$) keep G5 committed across the trough without breaking any hard temporal lock—making only **~5.97%** of the 65,536-state space feasible.

---

## 4. Deterministic 24-Hour Priority-Rule Simulator Equations

### 4.1 Feature Normalization
Static generator features are normalized once to $[0, 1]$:

$$\hat{b}_g = \frac{b_g - \min_k b_k}{\max_k b_k - \min_k b_k}, \qquad \widehat{SU}_g = \frac{SU_g - \min_k SU_k}{\max_k SU_k - \min_k SU_k}$$

### 4.2 Hourly Priority Score, Temporal Locks & Commitment ($t = 1, \dots, 24$)
Track each unit's previous state $u_{g,t-1} \in \{0,1\}$, signed consecutive-hour streak $\sigma_{g,t-1}$ (positive if ON, negative if OFF), and cumulative ON hours $h_{g,t-1} = \sum_{\tau=1}^{t-1} u_{g,\tau}$. Define cumulative duty cycle:

$$r_{g,t-1} = \begin{cases} r_g^{\text{target}}, & t = 1 \text{ (zero artificial bias before horizon starts)} \\ \dfrac{h_{g,t-1}}{t - 1}, & t \ge 2 \end{cases}$$

1. **Hard Minimum Up/Down Locks**:
   - **Must-ON** if $u_{g,t-1} = 1$ and $\sigma_{g,t-1} < MUT_g \implies u_{g,t} = 1$.
   - **Must-OFF** if $u_{g,t-1} = 0$ and $-\sigma_{g,t-1} < MDT_g \implies u_{g,t} = 0$.
2. **Priority Score** (evaluated for all remaining unlocked units; **lower score = higher priority**):

$$\text{score}_{g,t}(\boldsymbol{\theta}) = \theta_1 \hat{b}_g + \theta_2 \widehat{SU}_g (1 - u_{g,t-1}) - \theta_3 u_{g,t-1} + \theta_4 \left(r_{g,t-1} - r_g^{\text{target}}\right)$$

   - $\theta_1 \hat{b}_g$: penalizes high marginal fuel cost (economic merit).
   - $\theta_2 \widehat{SU}_g (1 - u_{g,t-1})$: penalizes starting currently OFF units with high startup cost.
   - $-\theta_3 u_{g,t-1}$: rewards keeping already-ON units online (hysteresis / anti-chatter).
   - $\theta_4 (r_{g,t-1} - r_g^{\text{target}})$: proportional feedback controller—units below target duty cycle get a negative (higher-priority) score; overworked units get a positive (lower-priority) score.
3. **Greedy Reserve-Covering Commitment**: Starting from the must-ON capacity $C_t = \sum_{g \in \text{MustON}} P_{\max,g}$, sort unlocked units by ascending $\text{score}_{g,t}(\boldsymbol{\theta})$ (deterministic tie-break by ascending generator index $g$) and commit them sequentially ($u_{g,t} = 1$) until $C_t \ge 1.10 D_t$ (or all unlocked units are ON). Any remaining shortfall is $\delta_t^{\text{res}} = \max(0, 1.10 D_t - C_t)$.
4. **Merit-Order MW Dispatch**: Initialize $P_{g,t} = u_{g,t} P_{\min,g}$, remaining demand $\Delta D = D_t - \sum_g P_{g,t}$. Iterate through committed units in ascending order of $b_g$, assigning $\Delta P_g = \min(\Delta D, P_{\max,g} - P_{\min,g})$, $P_{g,t} \leftarrow P_{g,t} + \Delta P_g$, $\Delta D \leftarrow \Delta D - \Delta P_g$. Any unserved load is $\delta_t^{\text{load}} = \max(0, \Delta D)$.

### 4.3 Scalar Objective Function $J(\boldsymbol{\theta})$ (Minimized)
Define per-unit 24-hour switching count and terminal duty cycle:

$$s_g = \sum_{t=1}^{24} |u_{g,t} - u_{g,t-1}|, \qquad r_g = \frac{1}{24} \sum_{t=1}^{24} u_{g,t}$$

The scalar objective function $J(\boldsymbol{\theta})$ (in RM-equivalent composite cost) is:

$$J(\boldsymbol{\theta}) = \underbrace{\sum_{t=1}^{24} \sum_{g=1}^{10} \Big[ u_{g,t}\big(a_g + b_g P_{g,t} + c_g P_{g,t}^2\big) + SU_g \, u_{g,t}(1 - u_{g,t-1}) \Big]}_{\text{Monetary Fuel + Startup Cost (RM)}} + w_{\text{sw}} \sum_{g=1}^{10} s_g + w_{\text{duty}} \sum_{g=1}^{10} (r_g - r_g^{\text{target}})^2 + w_{\text{def}} \sum_{t=1}^{24} (\delta_t^{\text{res}} + \delta_t^{\text{load}})$$

Default operating weights: $w_{\text{sw}} = 1{,}500\text{ RM/switch}$, $w_{\text{duty}} = 250{,}000\text{ RM}$, $w_{\text{def}} = 20{,}000\text{ RM/MW}$. Every feasible schedule satisfies $\delta_t^{\text{res}} = \delta_t^{\text{load}} = 0$ (zero deficit penalty) and zero MUT/MDT violations by construction.

---

## 5. Mathematical Structure of the Landscape (Why This Differentiates GA and ACO)

1. **Positive Ray Invariance & Epistasis**: Because the simulator only uses the *ordering* of $\text{score}_{g,t}(\boldsymbol{\theta})$, multiplying $\boldsymbol{\theta}$ by any positive scalar $c > 0$ yields the exact same schedule: $J(c\boldsymbol{\theta}) = J(\boldsymbol{\theta})$. Thus the effective policy space is the 3D projective simplex of *weight ratios* $\theta_1 : \theta_2 : \theta_3 : \theta_4$, creating coupled bit-block dependencies (**epistasis**) across all four 4-bit nibbles.
2. **Discontinuous Feasibility Cliffs & Local Optima**: Crossing a ranking swap boundary at hour $t$ can trigger a 6-hour MDT lock that cascades into an Hour-20 reserve shortfall (+800,000 RM cliff). Exhaustive post-hoc auditing of all 65,536 states confirms hundreds of distinct objective levels, thousands of Hamming-1 local optima, a narrow feasible pocket (~5.97%), and a tiny global-optimal target set (~0.04%).

---

## 6. Algorithm Formulations Under Identical Budget ($B = N \times K = 30 \times 30 = 900$)

### 6.1 Genetic Algorithm (GA)
- **Population**: $N = 30$ binary strings $\mathbf{b}^{(i)} \in \{0,1\}^{16}$ initialized uniformly at random.
- **Elitism**: Preserve the single best chromosome ($E = 1$) unchanged into generation $t+1$.
- **Selection**: $k$-way minimization tournament ($k = 3$): sample $k$ indices with replacement and return $\arg\min J$. Crucially, tournament selection is **strictly ordinal (shift-invariant)**—a 50 RM difference between $607{,}061$ and $607{,}111$ RM exerts the exact same selection pressure regardless of the $+560{,}000$ RM fixed base-load offset.
- **Single-Point Crossover** ($p_c = 0.85$): Draw cut index $m \sim \text{Uniform}\{1, \dots, 15\}$; form $\mathbf{c}_1 = \mathbf{p}_1[0:m] \| \mathbf{p}_2[m:16]$ and $\mathbf{c}_2 = \mathbf{p}_2[0:m] \| \mathbf{p}_1[m:16]$.
- **Bit-Flip Mutation** ($p_{\text{mut}} = 1/16 = 0.0625$): Flip each bit independently ($b_j \leftarrow 1 - b_j$) with probability $p_{\text{mut}}$.

### 6.2 Ant Colony Optimization (ACO)
- **Pheromone State**: 16 bit-weight pairs $(w_{0,j}, w_{1,j})$ for $j = 0, \dots, 15$, initialized to $(1.0, 1.0)$.
- **Ant Construction** ($N = 30$ ants per iteration): For each slot $j = 0, \dots, 15$, sample $b_j \sim \text{Bernoulli}(p_j)$ where

$$p_j = \frac{w_{1,j}}{w_{0,j} + w_{1,j}}$$

- **Evaporation**: Decay all 32 weights by $(1 - \rho)$ (default $\rho = 0.15$) with numerical safety floor $10^{-9}$:

$$w_{v,j} \leftarrow \max\!\big(10^{-9},\; (1 - \rho) w_{v,j}\big), \qquad v \in \{0, 1\},\; j = 0, \dots, 15$$

- **Pheromone Deposit**: Every ant $k = 1, \dots, N$ deposits $\Delta\tau_k = \frac{Q}{J(\boldsymbol{\theta}^{(k)}) + 1}$ ($Q = 10^6$) onto its chosen bit weights:

$$w_{b_{k,j},\, j} \leftarrow w_{b_{k,j},\, j} + \frac{Q}{J(\boldsymbol{\theta}^{(k)}) + 1}$$

### 6.3 Analytical Prediction: Why GA Outperforms Univariate-Bit ACO Here
1. **Deposit Signal-to-Noise Dilution**: Infeasible ants ($J \ge 1.44\times 10^6$) deposit $\Delta\tau \le 0.69$, while feasible ants ($J \approx 6.07\times 10^5$) deposit $\Delta\tau \approx 1.65$—a strong $2.4\times$ contrast that lets ACO escape infeasibility much faster than Random Search. However, *inside* the feasible region ($607{,}061$ vs. $607{,}150$ RM), the additive 560,000 RM base-load cost compresses deposit contrast to $\frac{607150}{607061} - 1 = \mathbf{0.015\%}$, which is overwhelmed by finite-sample Bernoulli noise across $N = 30$ ants. GA's tournament selection is completely immune to additive cost offsets.
2. **Factorized Marginal Blindness to Coupled Bits**: ACO models $P(\mathbf{b}) = \prod_{j=0}^{15} p_j^{b_j}(1-p_j)^{1-b_j}$, discarding cross-bit correlations inside 4-bit integers and across $(\theta_1, \theta_2, \theta_3, \theta_4)$ ratio rays. GA retains intact coupled 16-bit individuals via elitism and recombines coherent 4-bit parameter slices via single-point crossover.

---

## 7. Limitations Compared to Exact MILP Solvers

1. **Restricted Policy Subspace**: Any schedule realizable by a static 4-weight priority rule lies in a tiny subset ($2^{16}$) of the full $2^{240}$ commitment space; a full MILP solver can pick arbitrary non-parametric hour-specific unit swaps (achieving $563{,}937.7$ RM pure fuel+startup on Kazarlis vs. $566{,}484.6$ RM for the best 16-bit priority rule—a modest **0.45%** structural optimality gap for a $15\times$ bit compression).
2. **Merit-Order vs. Exact Quadratic Economic Dispatch**: Sorting by linear $b_g$ ignores quadratic curvature $c_g P^2$. Post-hoc verification via exact $\lambda$-iteration quadratic ED measures the exact dispatch gap (typically $< 0.25\%$) because $c_g \ll b_g / P_{\max,g}$.
3. **Simplified Physical Constraints**: As in the standard Kazarlis benchmark, ramp-up/ramp-down rate limits, two-tier hot/cold exponential startup costs, transmission DC/AC power flow limits, and reserve deliverability constraints are omitted here; MILP/MIQP solvers natively incorporate them at the cost of exponential worst-case branch-and-bound runtime as fleet size scales.
4. **Stochastic Non-Determinism**: Unlike exact MILP branch-and-bound (which returns a proven dual optimality gap), GA and ACO provide no global optimality certificate, requiring multi-seed statistical evaluation (30 seeds, Wilcoxon tests).
