"""
uc_model.py — Power System Model ONLY (Data + Direct 4-Bit Ints + Level-1 & Level-2 Equations)
Each station's gene is a native 4-bit unsigned integer q_i in 0b0000..0b1111 (0..15):
  b_i     = q_i / 15.0  in [0, 1]
  D_cut,i = D_base + D_step * q_i  [MW]
Zero bit-list encode/decode wrappers, zero duplicated physics loops.

Local Real-Data CSV Files Loaded by load_grid("gso") (all inside this tnb_uc/ folder):
  1. gso_power_stations_taac2024.csv               (https://www.gso.org.my/SystemData/PowerStation.aspx)
  2. SystemDemand(01-Nov-2026_to_01-Dec-2026).csv  (https://www.gso.org.my/SystemData/SystemDemand.aspx)
  3. gso_currentgen_1month.csv                     (https://www.gso.org.my/SystemData/CurrentGen.aspx)
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
STATIONS_CSV = os.path.join(BASE_DIR, "gso_power_stations_taac2024.csv")
DEMAND_CSV   = os.path.join(BASE_DIR, "SystemDemand(01-Nov-2026_to_01-Dec-2026).csv")
GEN_CSV      = os.path.join(BASE_DIR, "gso_currentgen_1month.csv")

# ===========================================================================
# Global Constants — Malaysian RP4 (2025-2027) Regulated Tariffs & Bit Width
# Source: Single Buyer Malaysia & Suruhanjaya Tenaga (singlebuyer.com.my, st.gov.my)
# ===========================================================================
BITS_PER_GEN = 4
BIT_MASK_4   = (1 << BITS_PER_GEN) - 1   # 0b1111 = 15 (max 4-bit unsigned value)
HOURS        = 24
RESERVE_FRAC = 0.10                      # 10% N-1 spinning reserve requirement

EXCHANGE_RM_USD     = 4.307
COAL_USD_MT         = 97.00
COAL_MMBTU_MT       = 21.83              # 5,500 kcal/kg GAR Malaysian coal grade
COAL_RM_MMBTU       = (COAL_USD_MT * EXCHANGE_RM_USD) / COAL_MMBTU_MT  # 19.138 RM/mmBTU
GAS_T1_RM_MMBTU     = 35.00              # Tier 1 regulated piped gas (<800 mmscfd)
GAS_T2_RM_MMBTU     = 46.00              # Tier 2 LNG / 13% Brent indexed gas (>800 mmscfd)
GAS_MID_RM_MMBTU    = 0.5 * (GAS_T1_RM_MMBTU + GAS_T2_RM_MMBTU)
RP4_BASE_GEN_RM_MWH = 324.20             # 32.42 sen/kWh RP4 base generation charge

# Malaysian plant-class techno-economic lookup (ST Malaysian ESI stats & TNB specs)
# (heat_rate_mmBTU_MWh, fuel_RM_mmBTU, vom_RM_MWh, pmin_frac, su_RM_MW, noload_RM_MWh, labour_RM_MWh)
MALAYSIA_CLASS_PARAMS = {
    "Coal-USC": (8.5,  COAL_RM_MMBTU,    18.0, 0.40, 150.0, 18.0, 1.2),
    "Coal-Sub": (9.5,  COAL_RM_MMBTU,    22.0, 0.40, 160.0, 20.0, 1.3),
    "Hydro":    (0.0,  0.0,               6.0, 0.10,   5.0,  2.0, 0.6),
    "CCGT-New": (6.5,  GAS_T1_RM_MMBTU,  11.0, 0.35,  65.0, 14.0, 0.8),
    "CCGT-Mid": (7.2,  GAS_MID_RM_MMBTU, 14.0, 0.35,  75.0, 16.0, 0.9),
    "CCGT-Old": (7.8,  GAS_T2_RM_MMBTU,  16.0, 0.35,  80.0, 18.0, 1.0),
    "Gas-Conv": (9.2,  GAS_T2_RM_MMBTU,  20.0, 0.35, 110.0, 22.0, 1.1),
    "Gas-OCGT": (10.2, GAS_T2_RM_MMBTU,  24.0, 0.20,  45.0, 25.0, 0.8),
}


# ===========================================================================
# Typed Data Structs (C++-style plain data containers)
# ===========================================================================
@dataclass(frozen=True)
class Generator:
    short_name: str
    fuel: str
    gen_class: str
    p_min: float
    p_max: float
    a_fuel: float      # RM/h no-load fuel cost
    b_fuel: float      # RM/MWh linear fuel rate
    c_fuel: float      # RM/(MW^2 h) quadratic curvature
    vom: float         # RM/MWh variable maintenance
    labour: float      # RM/h active shift crew labour
    su_rm: float       # RM/startup


@dataclass(frozen=True)
class DayProfile:
    day: str
    demand: Tuple[float, ...]
    solar: Tuple[float, ...]
    net: Tuple[float, ...]
    coal_act: Tuple[float, ...]
    gas_act: Tuple[float, ...]
    hydro_act: Tuple[float, ...]


@dataclass(frozen=True)
class GridModel:
    mode: str
    prefix: str
    title: str
    units: Tuple[Generator, ...]
    init_u: Optional[Tuple[int, ...]]    # Fixed t=0 states (kazarlis) or None (periodic midnight)
    total_dispatchable_mw: float
    taac_solar_mw: float
    taac_solar_count: int
    d_cut_base_mw: float
    d_cut_step_mw: float
    d_cut_span_mw: float
    hydro_daily_cap_mwh: Optional[float]
    pen_blackout: float
    pen_reserve: float
    pen_waste: float
    pen_spill: float
    pen_hydro_exc: float
    all_days: Tuple[str, ...]
    profiles: Dict[str, DayProfile]
    peak_day: str
    low_day: str
    train_days: Tuple[str, ...]
    has_real_gso: bool
    gso_rates: Optional[Tuple[float, float, float]]
    stats: Dict[str, object]

    @property
    def n_gen(self) -> int:
        return len(self.units)

    @property
    def n_bits(self) -> int:
        return len(self.units) * BITS_PER_GEN


# ===========================================================================
# 1. Mode A Loader: Academic Benchmark — Kazarlis (1996) + District X
# ===========================================================================
def _load_kazarlis_grid() -> GridModel:
    demand = (
        700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
        1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
        1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
    )
    sector_max = {"Residential": 620.0, "Commercial": 560.0, "Industrial": 575.0}
    specs = [
        ("Unit 1",  "Coal", "Coal-Base", 150.0, 455.0, 1000.0, 16.19, 0.00048, 15.0, 450.0, 4500.0),
        ("Unit 2",  "Coal", "Coal-Base", 150.0, 455.0,  970.0, 17.26, 0.00031, 15.0, 450.0, 5000.0),
        ("Unit 3",  "Gas",  "CCGT-Mid",   20.0, 130.0,  700.0, 16.60, 0.00200, 10.0, 280.0,  550.0),
        ("Unit 4",  "Gas",  "CCGT-Mid",   20.0, 130.0,  680.0, 16.50, 0.00211, 10.0, 280.0,  560.0),
        ("Unit 5",  "Gas",  "CCGT-Mid",   25.0, 162.0,  450.0, 19.70, 0.00398, 10.0, 280.0,  900.0),
        ("Unit 6",  "Gas",  "GT-Shldr",   20.0,  80.0,  370.0, 22.26, 0.00712, 12.0, 180.0,  170.0),
        ("Unit 7",  "Gas",  "GT-Shldr",   25.0,  85.0,  480.0, 27.74, 0.00079, 12.0, 180.0,  260.0),
        ("Unit 8",  "Gas",  "OCGT-Peak",  10.0,  55.0,  660.0, 25.92, 0.00413, 14.0, 120.0,   30.0),
        ("Unit 9",  "Gas",  "OCGT-Peak",  10.0,  55.0,  665.0, 27.27, 0.00222, 14.0, 120.0,   30.0),
        ("Unit 10", "Gas",  "OCGT-Peak",  10.0,  55.0,  670.0, 27.79, 0.00173, 14.0, 120.0,   30.0),
    ]
    units = tuple(Generator(*row) for row in specs)
    tot_cap, d_peak, d_avg = sum(u.p_max for u in units), max(demand), sum(demand) / 24.0
    zeros24 = (0.0,) * 24

    return GridModel(
        mode="kazarlis", prefix="kazarlis_",
        title="Academic Benchmark — 10-Unit Kazarlis (1996) + District X",
        units=units, init_u=(1, 1, 0, 0, 0, 0, 0, 0, 0, 0),
        total_dispatchable_mw=tot_cap, taac_solar_mw=0.0, taac_solar_count=0,
        d_cut_base_mw=0.0, d_cut_step_mw=100.0, d_cut_span_mw=1500.0,
        hydro_daily_cap_mwh=None,
        pen_blackout=5000.0, pen_reserve=1500.0, pen_waste=25.0, pen_spill=2000.0, pen_hydro_exc=0.0,
        all_days=("District-X",),
        profiles={"District-X": DayProfile("District-X", demand, zeros24, demand, zeros24, zeros24, zeros24)},
        peak_day="District-X", low_day="District-X", train_days=("District-X",),
        has_real_gso=False, gso_rates=None,
        stats={
            "sector_max": sector_max, "peak_mw": d_peak, "avg_mw": d_avg,
            "df": sum(sector_max.values()) / d_peak,
            "lf": d_avg / d_peak, "uf": d_peak / tot_cap,
            "reserve_margin": (tot_cap - d_peak) / d_peak,
        },
    )


# ===========================================================================
# 2. Mode B Loader: Real Peninsular Malaysia Grid (100% From 3 GSO CSVs)
# ===========================================================================
def _classify_station(fuel: str, ptype: str, exp_yr: int) -> str:
    if fuel == "Coal":  return "Coal-USC" if exp_yr >= 2040 else "Coal-Sub"
    if fuel == "Water": return "Hydro"
    if ptype == "OCGT": return "Gas-OCGT"
    if ptype == "Conventional Thermal": return "Gas-Conv"
    return "CCGT-New" if exp_yr >= 2036 else ("CCGT-Mid" if exp_yr >= 2026 else "CCGT-Old")


def _shorten_name(name: str, ptype: str) -> str:
    for tok in (" Sdn Bhd", " Sdn. Bhd.", " Power Plant (Block 1, 2, 3)", " (under extension)", " Consortium", ", Port Dickson"):
        name = name.replace(tok, "")
    name = (
        name.replace("Kapar Energy Ventures", "Kapar EV")
            .replace("Southern Power Generation", "Southern Power")
            .replace("Kuala Langat Power Plant", "Kuala Langat")
    )
    if "PD1" in ptype or "PD2" in ptype: return f"{name} ({ptype.split()[-1]})"
    if "U3-U6" in ptype:                 return f"{name} (Coal U3-U6)"
    if ptype == "Conventional Thermal":  return f"{name} (Gas Conv)"
    return name


def _load_gso_grid() -> GridModel:
    # 1) Stations table (gso_power_stations_taac2024.csv)
    st_df = pd.read_csv(STATIONS_CSV, encoding="utf-8-sig")
    solar_mask = st_df["fuel"].str.strip() == "Solar"
    solar_cap_mw = float(st_df.loc[solar_mask, "capacity_mw"].sum())
    solar_count  = int(solar_mask.sum())

    unit_list = []
    for r in st_df.loc[~solar_mask].itertuples(index=False):
        name, fuel, ptype = str(r.name).strip(), str(r.fuel).strip(), str(r.type).strip()
        pmax = float(r.capacity_mw)
        exp_yr = int(str(r.ppa_sla_expiry_year).strip().split()[0])
        cls = _classify_station(fuel, ptype, exp_yr)
        hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = MALAYSIA_CLASS_PARAMS[cls]
        b_fuel = hr * fp
        unit_list.append(Generator(
            short_name=_shorten_name(name, ptype), fuel=fuel, gen_class=cls,
            p_min=round(pmf * pmax, 2), p_max=pmax,
            a_fuel=nl_mw * pmax, b_fuel=b_fuel, c_fuel=0.004 * b_fuel / max(pmax, 1.0),
            vom=vom, labour=lab_mw * pmax, su_rm=su_mw * pmax,
        ))

    cls_rank = {"Coal-USC": 0, "Coal-Sub": 1, "Hydro": 2, "CCGT-New": 3,
                "CCGT-Mid": 4, "CCGT-Old": 5, "Gas-Conv": 6, "Gas-OCGT": 7}
    units = tuple(sorted(unit_list, key=lambda u: (cls_rank[u.gen_class], -u.p_max, u.short_name)))
    tot_disp = sum(u.p_max for u in units)

    # 2) Real 10-min demand & fuel mix aggregated to hourly means via pandas
    dem_df = pd.read_csv(DEMAND_CSV, encoding="utf-8-sig")
    dem_dt = pd.to_datetime(dem_df["DT"].str.strip(), format="%d-%m-%y %H:%M")
    dem_hr = dem_df.assign(day=dem_dt.dt.strftime("%Y-%m-%d"), hr=dem_dt.dt.hour).groupby(["day", "hr"])["MW"].mean()

    gen_df = pd.read_csv(GEN_CSV, encoding="utf-8-sig")
    fuel_cols = ["Coal", "Gas", "CoGen", "Oil", "Hydro", "Solar", "Total_MW"]
    fuel_max = {c: float(gen_df[c].max()) for c in fuel_cols}
    gen_hr = gen_df.assign(day=gen_df["DT"].str[:10], hr=gen_df["DT"].str[11:13].astype(int)).groupby(["day", "hr"])[fuel_cols].mean()

    all_days = tuple(sorted(gen_hr.index.get_level_values("day").unique()))
    profiles: Dict[str, DayProfile] = {}
    for day in all_days:
        g_day = gen_hr.loc[day]
        d_tot = tuple(float(dem_hr.get((day, h), g_day.at[h, "Total_MW"])) for h in range(HOURS))
        d_sol = tuple(float(g_day.at[h, "Solar"]) for h in range(HOURS))
        d_net = tuple(d_tot[h] - d_sol[h] for h in range(HOURS))
        profiles[day] = DayProfile(
            day, d_tot, d_sol, d_net,
            tuple(float(g_day.at[h, "Coal"])  for h in range(HOURS)),
            tuple(float(g_day.at[h, "Gas"])   for h in range(HOURS)),
            tuple(float(g_day.at[h, "Hydro"]) for h in range(HOURS)),
        )

    peak_day   = max(all_days, key=lambda d: max(profiles[d].demand))
    low_day    = min(all_days, key=lambda d: min(profiles[d].net))
    # 4-bit quantization window [d_cut_base_mw .. d_cut_top_mw] bracketing the real 31-day net load
    # (floored/ceiled to 100 MW so q=0 is always ON and q=15 is always OFF)
    net_min_hr    = min(min(profiles[d].net) for d in all_days)
    net_max_hr    = max(max(profiles[d].net) for d in all_days)
    d_cut_base_mw = float(int(net_min_hr // 100) * 100)            # 12,600 MW (< 12,698 MW min)
    d_cut_top_mw  = float((int(net_max_hr // 100) + 1) * 100)      # 21,600 MW (> 21,509 MW max)
    d_cut_span_mw = d_cut_top_mw - d_cut_base_mw                   #  9,000 MW active load swing
    d_cut_step_mw = d_cut_span_mw / BIT_MASK_4                     #    600 MW per 4-bit step (9000/15)
    m_pk, m_avg = float(dem_df["MW"].max()), float(dem_df["MW"].mean())
    sum_fp = sum(fuel_max[k] for k in ("Coal", "Gas", "Hydro", "Solar", "CoGen", "Oil"))
    pk_dem = profiles[peak_day].demand

    def _wavg(sub):
        return sum((u.b_fuel + u.vom + (u.a_fuel + u.labour) / u.p_max) * u.p_max for u in sub) / sum(u.p_max for u in sub)

    gso_rates = (
        _wavg([u for u in units if u.fuel == "Coal"]),
        _wavg(sorted([u for u in units if u.fuel == "Gas"], key=lambda u: u.b_fuel + u.vom)[:9]),
        _wavg([u for u in units if u.fuel == "Water"]),
    )
    return GridModel(
        mode="gso", prefix="gso_",
        title=f"Real Peninsular Malaysia Grid — {len(units)} TAAC 2024 Stations + {len(all_days)}-Day GSO Data",
        units=units, init_u=None,
        total_dispatchable_mw=tot_disp, taac_solar_mw=solar_cap_mw, taac_solar_count=solar_count,
        d_cut_base_mw=d_cut_base_mw,
        d_cut_step_mw=d_cut_step_mw,
        d_cut_span_mw=d_cut_span_mw,
        hydro_daily_cap_mwh=18000.0,
        pen_blackout=50000.0, pen_reserve=10000.0, pen_waste=50.0, pen_spill=20000.0, pen_hydro_exc=2000.0,
        all_days=all_days, profiles=profiles, peak_day=peak_day, low_day=low_day, train_days=(low_day, peak_day),
        has_real_gso=True, gso_rates=gso_rates,
        stats={
            "n_days": len(all_days), "start_day": all_days[0], "end_day": all_days[-1],
            "peak_mw": m_pk, "min_mw": float(dem_df["MW"].min()), "avg_mw": m_avg,
            "net_min_hr": net_min_hr, "net_max_hr": net_max_hr,
            "lf": m_avg / m_pk, "lf_peak_day": (sum(pk_dem) / 24.0) / max(pk_dem),
            "uf": m_pk / tot_disp, "uf_total": m_pk / (tot_disp + solar_cap_mw),
            "reserve_margin": (tot_disp - m_pk) / m_pk,
            "fuel_peaks": fuel_max, "sum_fuel_peaks": sum_fp,
            "df": sum_fp / fuel_max["Total_MW"],
        },
    )


def load_grid(mode: str = "gso") -> GridModel:
    if mode == "kazarlis": return _load_kazarlis_grid()
    if mode == "gso":      return _load_gso_grid()
    raise ValueError(f"Unknown mode '{mode}'. Use 'kazarlis' or 'gso'.")


# ===========================================================================
# 3. Direct 4-Bit Integer Mapping & Single Unified 2-Level Simulator
#    q_vec[i] IS directly the 4-bit binary integer 0b0000..0b1111 (0..15).
# ===========================================================================
def q_to_bin_str(q_vec: Sequence[int]) -> str:
    """Format N 4-bit integers as space-separated binary words (e.g. '0000 1010 ...')."""
    return " ".join(f"{q:04b}" for q in q_vec)


def dcut_from_q(q_vec: Sequence[int], grid: GridModel):
    """Map 4-bit integers q_i in 0b0000..0b1111 directly to cut-in thresholds D_cut,i (MW)."""
    base, step = grid.d_cut_base_mw, grid.d_cut_step_mw
    return [base + step * q for q in q_vec]


def dcut_from_b(b_vec: Sequence[float], grid: GridModel):
    """Map continuous b_i in [0, 1] directly to cut-in thresholds D_cut,i (MW)."""
    base, span = grid.d_cut_base_mw, grid.d_cut_span_mw
    return [base + span * b for b in b_vec]


def simulate_day(dcut: Sequence[float], grid: GridModel, day: Optional[str] = None, full: bool = False):
    """
    Single unified Level-1 (Heaviside unit-step scheduling) + Level-2 (RM cost) engine:
      u_i(t)   = u( D_net(t) - D_cut,i ) in {0, 1}
      alpha(t) = clip( [D_net(t) - sum u_i P_min,i] / [sum u_i(P_max,i - P_min,i)], 0, 1 )
      G_i(t)   = u_i(t) * [ P_min,i + alpha(t)*(P_max,i - P_min,i) ],   S(t) = sum G_i(t)
      C_RM     = sum[Fuel + Startup + VOM*G + Labour*u] + Guardrail Penalties
    Returns scalar float RM/day when full=False, or detailed breakdown dict when full=True.
    """
    if day is None:
        day = grid.peak_day
    d_net_24 = grid.profiles[day].net
    units, n = grid.units, grid.n_gen
    r_mult = 1.0 + RESERVE_FRAC

    c_fuel = c_su = c_maint = c_labour = 0.0
    unmet = rdef = waste = spill = coal_mwh = gas_mwh = hydro_mwh = 0.0
    prev_on = [bool(x) for x in grid.init_u] if grid.init_u is not None else [d_net_24[0] >= dc - 1e-12 for dc in dcut]

    if full:
        u_mat, g_mat, s_tot, cap_on, alpha_vec = [], [], [], [], []
        coal_hr, gas_hr, hydro_hr = [0.0]*HOURS, [0.0]*HOURS, [0.0]*HOURS
        uptime_hrs = [0] * n

    for t in range(HOURS):
        dn = d_net_24[t]
        req = r_mult * dn
        cur_on = [dn >= dc - 1e-12 for dc in dcut]

        spmin = spmax = 0.0
        for i in range(n):
            if cur_on[i]:
                spmin += units[i].p_min
                spmax += units[i].p_max

        sp = spmax - spmin
        alpha = (dn - spmin) / sp if sp > 1e-9 else 0.0
        if alpha < 0.0:   alpha = 0.0
        elif alpha > 1.0: alpha = 1.0

        st = 0.0
        if full:
            g_t = [0.0] * n
        for i in range(n):
            if cur_on[i]:
                u = units[i]
                pg = u.p_min + alpha * (u.p_max - u.p_min)
                st += pg
                c_fuel += u.a_fuel + u.b_fuel * pg + u.c_fuel * pg * pg
                c_maint += u.vom * pg
                c_labour += u.labour
                if not prev_on[i]:
                    c_su += u.su_rm
                if u.fuel == "Water":
                    hydro_mwh += pg
                    if full: hydro_hr[t] += pg
                elif full:
                    if u.fuel == "Coal": coal_mwh += pg; coal_hr[t] += pg
                    else:                gas_mwh  += pg; gas_hr[t]  += pg
                if full:
                    g_t[i] = pg
                    uptime_hrs[i] += 1
        prev_on = cur_on

        if st < dn:      unmet += dn - st
        elif st > dn:    spill += st - dn
        if spmax < req:  rdef  += req - spmax
        else:            waste += spmax - req

        if full:
            u_mat.append([1 if x else 0 for x in cur_on])
            g_mat.append(g_t); s_tot.append(st); cap_on.append(spmax); alpha_vec.append(alpha)

    hcap = grid.hydro_daily_cap_mwh
    hyd_exc = (hydro_mwh - hcap) if (hcap is not None and hydro_mwh > hcap) else 0.0
    c_op = c_fuel + c_su + c_maint + c_labour
    c_pen = (
        grid.pen_blackout * unmet + grid.pen_reserve * rdef + grid.pen_waste * waste
        + grid.pen_spill * spill + grid.pen_hydro_exc * hyd_exc
    )
    if not full:
        return c_op + c_pen

    return {
        "day": day, "total_rm": c_op + c_pen, "operating_rm": c_op,
        "fuel_rm": c_fuel, "startup_rm": c_su, "maint_rm": c_maint,
        "labour_rm": c_labour, "penalty_rm": c_pen,
        "unmet_mwh": unmet, "res_def_mwh": rdef,
        "waste_cap_mwh": waste, "spill_mwh": spill, "hydro_exc_mwh": hyd_exc,
        "coal_mwh": coal_mwh, "gas_mwh": gas_mwh, "hydro_mwh": hydro_mwh,
        "solar_mwh": sum(grid.profiles[day].solar),
        "coal_hr": coal_hr, "gas_hr": gas_hr, "hydro_hr": hydro_hr,
        "total_uptime_h": sum(uptime_hrs), "uptime_hrs": uptime_hrs,
        "feasible": (unmet <= 1e-6 and rdef <= 1e-6 and spill <= 1e-6),
        "zero_blackout": (unmet <= 1e-6),
        "u_mat": u_mat, "g_mat": g_mat, "s_tot": s_tot, "cap_on": cap_on, "alpha_vec": alpha_vec,
    }


def evaluate_q_rm(q_vec: Sequence[int], grid: GridModel) -> float:
    """Fast training fitness evaluation directly from 4-bit int array q[0..N-1]."""
    dcut = dcut_from_q(q_vec, grid)
    return sum(simulate_day(dcut, grid, day=d) for d in grid.train_days) / float(len(grid.train_days))


def evaluate_b_rm(b_vec: Sequence[float], grid: GridModel) -> float:
    """Training fitness evaluation from continuous float vector b[0..N-1] (for manual sweeps)."""
    dcut = dcut_from_b(b_vec, grid)
    return sum(simulate_day(dcut, grid, day=d) for d in grid.train_days) / float(len(grid.train_days))


def evaluate_all_days_rm(dcut: Sequence[float], grid: GridModel) -> Dict[str, object]:
    per_day = [simulate_day(dcut, grid, day=d, full=True) for d in grid.all_days]
    n = float(len(per_day))
    return {
        "per_day": per_day,
        "mean_total_rm": sum(r["total_rm"] for r in per_day) / n,
        "mean_operating_rm": sum(r["operating_rm"] for r in per_day) / n,
        "mean_waste_mwh": sum(r["waste_cap_mwh"] for r in per_day) / n,
        "zero_blackout_days": sum(1 for r in per_day if r["zero_blackout"]),
        "strict_feasible_days": sum(1 for r in per_day if r["feasible"]),
    }


def actual_gso_operating_rm(grid: GridModel, day: Optional[str] = None) -> Optional[Dict[str, float]]:
    if not grid.has_real_gso or grid.gso_rates is None:
        return None
    p = grid.profiles[grid.peak_day if day is None else day]
    rc, rg, rh = grid.gso_rates
    cm, gm, hm, sm = sum(p.coal_act), sum(p.gas_act), sum(p.hydro_act), sum(p.solar)
    return {"day": p.day, "operating_rm": cm*rc + gm*rg + hm*rh, "coal_mwh": cm, "gas_mwh": gm, "hydro_mwh": hm, "solar_mwh": sm}
