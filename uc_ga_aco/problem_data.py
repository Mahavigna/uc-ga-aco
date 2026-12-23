"""
problem_data.py
---------------
Flat data tables and experiment constants for the 10-generator, 24-hour
Parametric Priority-Rule Unit Commitment (UC) benchmark.

Data source (cited from workspace references):
- Kazarlis, S. A., Bakirtzis, A. G., & Petridis, V. (1996), "A genetic algorithm
  solution to the unit commitment problem," IEEE Trans. Power Systems, 11(1), 83-92.
- Reproduced in workspace PDFs:
  * Vaisakh & Srinivas (2011), Applied Soft Computing 11, pp. 2863-2870, Table 2.
  * Sarjiya, Mulyawan, & Sudiarso (2015), JATIT 72(3), pp. 394-403, Tables II-III.

Notes on units & conventions:
- Monetary cost coefficients (a_g, b_g, c_g, SU_g) are adopted directly in RM
  (1:1 numerical mapping from the published Kazarlis 10-unit benchmark).
- Startup cost uses the single hot-start tier SU_g as specified in the parametric
  priority-rule formulation (two-tier cold-start cost and ramp limits are discussed
  under MILP limitations).
"""

# ---------------------------------------------------------------------------
# Problem dimensions
# ---------------------------------------------------------------------------
N_GEN = 10
HOURS = 24
N_WEIGHTS = 4
BITS_PER_WEIGHT = 4
N_BITS = N_WEIGHTS * BITS_PER_WEIGHT  # 16-bit chromosome / bit-slot vector
MAX_UINT4 = (1 << BITS_PER_WEIGHT) - 1  # 15

# ---------------------------------------------------------------------------
# 10-Generator thermal fleet parameters (Kazarlis 1996 benchmark)
# ---------------------------------------------------------------------------
GEN_NAMES = [f"G{g + 1}" for g in range(N_GEN)]

P_MIN   = [150.0, 150.0,  20.0,  20.0,  25.0,  20.0,  25.0,  10.0,  10.0,  10.0]  # MW
P_MAX   = [455.0, 455.0, 130.0, 130.0, 162.0,  80.0,  85.0,  55.0,  55.0,  55.0]  # MW
A_COEF  = [1000.0, 970.0, 700.0, 680.0, 450.0, 370.0, 480.0, 660.0, 665.0, 670.0]  # RM/h
B_COEF  = [16.19, 17.26, 16.60, 16.50, 19.70, 22.26, 27.74, 25.92, 27.27, 27.79]   # RM/MWh
C_COEF  = [0.00048, 0.00031, 0.00200, 0.00211, 0.00398,
           0.00712, 0.00079, 0.00413, 0.00222, 0.00173]                             # RM/(MW^2 h)
SU_COST = [4500.0, 5000.0, 550.0, 560.0, 900.0, 170.0, 260.0, 30.0, 30.0, 30.0]     # RM/start
MIN_UP  = [8, 8, 5, 5, 6, 3, 3, 1, 1, 1]                                            # hours
MIN_DN  = [8, 8, 5, 5, 6, 3, 3, 1, 1, 1]                                            # hours
INIT_STREAK = [8, 8, -5, -5, -6, -3, -3, -1, -1, -1]  # >0: hours ON, <0: hours OFF
INIT_STATE  = [1 if s > 0 else 0 for s in INIT_STREAK]

# ---------------------------------------------------------------------------
# 24-hour system load demand (MW) and 10% spinning reserve requirement
# ---------------------------------------------------------------------------
DEMAND = [
    700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
    1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
    1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
]
RESERVE_FRAC = 0.10
RESERVE = [RESERVE_FRAC * d for d in DEMAND]
REQ_CAP = [DEMAND[t] + RESERVE[t] for t in range(HOURS)]
TOTAL_INSTALLED_CAP = sum(P_MAX)  # 1662.0 MW (peak REQ_CAP at hr 12 is 1650.0 MW)

# ---------------------------------------------------------------------------
# Precomputed [0, 1] normalized features & merit-order dispatch index
# ---------------------------------------------------------------------------
B_MIN = min(B_COEF)
B_MAX = max(B_COEF)
SU_MIN = min(SU_COST)
SU_MAX = max(SU_COST)

B_HAT  = [(b - B_MIN) / (B_MAX - B_MIN) for b in B_COEF]
SU_HAT = [(s - SU_MIN) / (SU_MAX - SU_MIN) for s in SU_COST]

# Ascending linear fuel cost b_g for merit-order economic dispatch
MERIT_ORDER = sorted(range(N_GEN), key=lambda g: B_COEF[g])
HEADROOM = [P_MAX[g] - P_MIN[g] for g in range(N_GEN)]

# ---------------------------------------------------------------------------
# Class-balanced target duty cycles r_g_target in [0, 1]
#   Base-load (455 MW: G1-G2)      -> 1.00
#   Mid-merit (130-162 MW: G3-G5)  -> 0.75
#   Shoulder  (80-85 MW: G6-G7)    -> 0.40
#   Peakers   (55 MW: G8-G10)      -> 0.25
# Creates genuine multi-objective tension between pure fuel minimization
# (which overworks cheaper G6/G8) and equalizing fleet runtime/wear by class.
# ---------------------------------------------------------------------------
R_TARGET = [1.00, 1.00, 0.75, 0.75, 0.75, 0.40, 0.40, 0.25, 0.25, 0.25]

# ---------------------------------------------------------------------------
# Scalar objective penalty weights
#   J(theta) = Fuel + Startup + w_sw * sum(s_g) + w_duty * sum((r_g - r_g_target)^2)
#              + w_def * total_deficit_MW
# ---------------------------------------------------------------------------
DEFAULT_W_SW = 1500.0       # RM per ON/OFF switching transition
DEFAULT_W_DUTY = 250000.0   # RM per unit squared duty-cycle error
DEFAULT_W_DEFICIT = 20000.0 # RM per MW of reserve/load shortfall (feasibility barrier)

# Fixed baseline parameter vector
DEFAULT_THETA = (0.5, 0.5, 0.5, 0.5)

# ---------------------------------------------------------------------------
# Shared experimental protocol (identical evaluation budget across methods)
# ---------------------------------------------------------------------------
POP_SIZE = 30
N_ITERS = 30
EVAL_BUDGET = POP_SIZE * N_ITERS  # 900 exact fitness evaluations per run
N_SEEDS = 30                      # >= 20 independent seeds required by rubric
SEEDS = list(range(N_SEEDS))      # deterministic seed list: 0, 1, ..., 29

# Default algorithm hyperparameters
GA_DEFAULT_P_CROSS = 0.85
GA_DEFAULT_P_MUT = 1.0 / N_BITS   # 0.0625 (1 expected bit flip per 16-bit string)
GA_DEFAULT_TOUR_K = 3
GA_DEFAULT_ELITISM = 1

ACO_DEFAULT_RHO = 0.15            # evaporation rate in (0, 1)
ACO_DEFAULT_Q = 1.0e6             # pheromone deposit numerator Q in Q / (J + 1)

# Parameter-sweep grids (identical 900-eval budget, 30 seeds each)
GA_PMUT_SWEEP = [0.01, 0.03, 0.0625, 0.125, 0.25, 0.40]
ACO_RHO_SWEEP = [0.05, 0.15, 0.30, 0.50, 0.70]

# Penalty-weight sensitivity regimes: (label, w_sw, w_duty)
PENALTY_REGIMES = [
    ("Pure Economic",   0.0,      0.0),
    ("Moderate Wear",   1500.0,   80000.0),
    ("Balanced (Main)", 1500.0,   250000.0),
    ("Strict Wear",     500.0,    600000.0),
]
