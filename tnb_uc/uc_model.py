"""
uc_model.py — Demand-Driven Parametric Scheduling Equation & Monolithic RM Cost
Flat procedural implementation (no classes).

Data Provenance:
- Generator Pmin/Pmax, quadratic fuel (a, b_fuel, c), startup SU, and 24h demand D(t):
  Kazarlis et al. (1996), IEEE Trans. Power Systems 11(1):83-92
  [reproduced in workspace PDFs: Vaisakh & Srinivas 2011 Table 2; Sarjiya 2015 Tables II-III].
- Variable O&M (VOM, RM/MWh) & active shift labour (RM/h ON):
  Peninsular Malaysia TNB / Suruhanjaya Tenaga utility-scale proxy bands
  (Coal VOM RM 10-25/MWh, CCGT VOM RM 5-15/MWh, plus shift crew hourly rates by unit size).
"""

N_GEN = 10
HOURS = 24
BITS_PER_GEN = 4
N_BITS = N_GEN * BITS_PER_GEN  # 40-bit binary string -> 2^40 = 1.10e12 states

# ---------------------------------------------------------------------------
# 1. Fixed External Demand Model: District X (3 Sub-Sectors -> 24h Total D(t))
# ---------------------------------------------------------------------------
# Published Kazarlis 24-hour total demand (MW)
DEMAND = (
    700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
    1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
    1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
)
# District X non-coincident sub-sector peak demands (Residential + Commercial + Industrial)
# Sum of individual max demands > simultaneous system peak (1500 MW) -> Diversity Factor DF > 1
SECTOR_MAX_MW = {"Residential": 620.0, "Commercial": 560.0, "Industrial": 575.0}

D_PEAK = max(DEMAND)                       # 1500.0 MW
D_AVG  = sum(DEMAND) / float(HOURS)        # 1131.25 MW
D_NORM = tuple(d / D_PEAK for d in DEMAND) # normalized demand d(t) in [0.467, 1.000]
RESERVE_FRAC = 0.10
REQ_CAP = tuple((1.0 + RESERVE_FRAC) * d for d in DEMAND)

# ---------------------------------------------------------------------------
# 2. Fixed 10-Generator Fleet & RM Cost Rates (Kazarlis + Malaysian O&M)
# ---------------------------------------------------------------------------
GEN_CLASS = ("Coal-Base", "Coal-Base", "CCGT-Mid", "CCGT-Mid", "CCGT-Mid",
             "GT-Shldr", "GT-Shldr", "OCGT-Peak", "OCGT-Peak", "OCGT-Peak")

P_MIN  = (150.0, 150.0,  20.0,  20.0,  25.0,  20.0,  25.0,  10.0,  10.0,  10.0)  # MW
P_MAX  = (455.0, 455.0, 130.0, 130.0, 162.0,  80.0,  85.0,  55.0,  55.0,  55.0)  # MW
A_FUEL = (1000.0, 970.0, 700.0, 680.0, 450.0, 370.0, 480.0, 660.0, 665.0, 670.0) # RM/h
B_FUEL = (16.19, 17.26, 16.60, 16.50, 19.70, 22.26, 27.74, 25.92, 27.27, 27.79)  # RM/MWh
C_FUEL = (0.00048, 0.00031, 0.00200, 0.00211, 0.00398,
          0.00712, 0.00079, 0.00413, 0.00222, 0.00173)                           # RM/(MW^2 h)
SU_RM  = (4500.0, 5000.0, 550.0, 560.0, 900.0, 170.0, 260.0, 30.0, 30.0, 30.0)   # RM/start
INIT_U = (1, 1, 0, 0, 0, 0, 0, 0, 0, 0)                                          # state at t=0

# Malaysian utility-scale O&M proxies: Variable Maintenance (RM/MWh) & Uptime Shift Labour (RM/h ON)
VOM_RM_MWH = (15.0, 15.0, 10.0, 10.0, 10.0, 12.0, 12.0, 14.0, 14.0, 14.0)        # RM/MWh
LABOUR_RM_H = (450.0, 450.0, 280.0, 280.0, 280.0, 180.0, 180.0, 120.0, 120.0, 120.0) # RM/h ON

TOTAL_INSTALLED_MW = sum(P_MAX)  # 1662.0 MW

# Standard Power System Factors for District X
DIVERSITY_FACTOR   = sum(SECTOR_MAX_MW.values()) / D_PEAK       # 1.170
LOAD_FACTOR        = D_AVG / D_PEAK                             # 0.754 (75.4%)
UTILIZATION_FACTOR = D_PEAK / TOTAL_INSTALLED_MW                # 0.903 (90.3%)

# Guardrail penalty rates in RM (so optimizer cannot cheat by causing blackouts or wasting capacity)
PEN_BLACKOUT_RM_MW = 5000.0  # RM per MW of unmet demand (S(t) < D(t))
PEN_RESERVE_RM_MW  = 1500.0  # RM per MW of spinning reserve shortfall (< 1.10*D(t))
PEN_WASTE_RM_MW    = 25.0    # RM per MW of wasted excess spinning capacity (> 1.10*D(t))
PEN_SPILL_RM_MW    = 2000.0  # RM per MW of overgeneration spill (S(t) > D(t))


# ---------------------------------------------------------------------------
# 3. 40-Bit Binary Decoder -> 10 Cut-In Parameters b = (b_1 .. b_10) in [0, 1]
# ---------------------------------------------------------------------------
def decode_b(bits):
    """Convert 40-bit string (10 x 4-bit unsigned ints) to b_i in [0, 1]."""
    b_vec = [0.0] * N_GEN
    for i in range(N_GEN):
        k = i * 4
        q = 8*bits[k] + 4*bits[k + 1] + 2*bits[k + 2] + bits[k + 3]
        b_vec[i] = q / 15.0
    return tuple(b_vec)


# ---------------------------------------------------------------------------
# 4. LEVEL 1: Singular Parameterized Scheduling Equation S(b, t) = sum G_i(t)
# ---------------------------------------------------------------------------
def schedule_equation(b_vec):
    """
    Pure demand-driven scheduling equation (NO cost formulas here):
      - Unit i is ON at hour t iff normalized demand d(t) = D(t)/D_peak >= b_i.
      - Loading fraction alpha(t) in [0, 1] scales online units smoothly from P_min to P_max:
            G_i(t) = u_i(t) * [ P_min_i + alpha(t) * (P_max_i - P_min_i) ]
            S(b, t) = sum_{i=1..10} G_i(t)
    Returns physical arrays for all 24 hours.
    """
    u_mat = [None] * HOURS
    g_mat = [None] * HOURS
    s_tot = [0.0] * HOURS
    cap_on = [0.0] * HOURS
    unmet_mw = [0.0] * HOURS
    res_def_mw = [0.0] * HOURS
    waste_mw = [0.0] * HOURS
    spill_mw = [0.0] * HOURS
    uptime_hrs = [0] * N_GEN

    for t in range(HOURS):
        dt_norm = D_NORM[t]
        dem = DEMAND[t]
        req = REQ_CAP[t]

        u_t = [1 if dt_norm >= b_vec[i] else 0 for i in range(N_GEN)]
        sum_pmin = 0.0
        sum_pmax = 0.0
        for i in range(N_GEN):
            if u_t[i]:
                sum_pmin += P_MIN[i]
                sum_pmax += P_MAX[i]
                uptime_hrs[i] += 1

        # Partial-ON to Full-ON loading factor alpha(t) in [0, 1]
        span = sum_pmax - sum_pmin
        if span > 1e-9:
            alpha = (dem - sum_pmin) / span
            if alpha < 0.0:
                alpha = 0.0
            elif alpha > 1.0:
                alpha = 1.0
        else:
            alpha = 0.0

        g_t = [
            (P_MIN[i] + alpha * (P_MAX[i] - P_MIN[i])) if u_t[i] else 0.0 for i in range(N_GEN)
        ]

        st = sum(g_t)

        u_mat[t] = u_t
        g_mat[t] = g_t
        s_tot[t] = st
        cap_on[t] = sum_pmax

        if st < dem:
            unmet_mw[t] = dem - st
        elif st > dem:
            spill_mw[t] = st - dem

        if sum_pmax < req:
            res_def_mw[t] = req - sum_pmax
        else:
            waste_mw[t] = sum_pmax - req  # excess spinning capacity above 10% reserve

    return u_mat, g_mat, s_tot, cap_on, unmet_mw, res_def_mw, waste_mw, spill_mw, uptime_hrs


# ---------------------------------------------------------------------------
# 5. LEVEL 2: Monolithic Daily Cost Function in Ringgit Malaysia (RM)
# ---------------------------------------------------------------------------
def total_cost_rm(b_vec, full=False):
    """
    Substitutes schedule_equation(b_vec) into the monolithic daily RM cost:
      C_total(b) = Fuel + Startup + Variable_Maint + Uptime_Labour
                   + Blackout_Pen + Reserve_Pen + Waste_Cap_Pen + Spill_Pen
    """
    u_mat, g_mat, s_tot, cap_on, unmet_mw, res_def_mw, waste_mw, spill_mw, uptime_hrs = (
        schedule_equation(b_vec)
    )

    c_fuel = 0.0
    c_su = 0.0
    c_maint = 0.0
    c_labour = 0.0
    prev = INIT_U

    for t in range(HOURS):
        u_t = u_mat[t]
        g_t = g_mat[t]
        for i in range(N_GEN):
            if u_t[i]:
                pg = g_t[i]
                c_fuel   += A_FUEL[i] + B_FUEL[i] * pg + C_FUEL[i] * pg * pg
                c_maint  += VOM_RM_MWH[i] * pg
                c_labour += LABOUR_RM_H[i]
                if prev[i] == 0:
                    c_su += SU_RM[i]
        prev = u_t

    tot_unmet = sum(unmet_mw)
    tot_rdef  = sum(res_def_mw)
    tot_waste = sum(waste_mw)
    tot_spill = sum(spill_mw)

    c_pen = (
        PEN_BLACKOUT_RM_MW * tot_unmet
        + PEN_RESERVE_RM_MW * tot_rdef
        + PEN_WASTE_RM_MW * tot_waste
        + PEN_SPILL_RM_MW * tot_spill
    )
    c_total = c_fuel + c_su + c_maint + c_labour + c_pen

    if not full:
        return c_total

    return {
        "total_rm": c_total,
        "operating_rm": c_fuel + c_su + c_maint + c_labour,
        "fuel_rm": c_fuel,
        "startup_rm": c_su,
        "maint_rm": c_maint,
        "labour_rm": c_labour,
        "penalty_rm": c_pen,
        "unmet_mwh": tot_unmet,
        "res_def_mwh": tot_rdef,
        "waste_cap_mwh": tot_waste,
        "spill_mwh": tot_spill,
        "total_uptime_h": sum(uptime_hrs),
        "uptime_hrs": uptime_hrs,
        "feasible": (tot_unmet <= 1e-9 and tot_rdef <= 1e-9 and tot_spill <= 1e-9),
        "u_mat": u_mat,
        "g_mat": g_mat,
        "s_tot": s_tot,
        "cap_on": cap_on,
    }
