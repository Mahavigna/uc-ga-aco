"""
uc_model.py — Unified 2-Mode Demand-Driven Parametric Generator Scheduling Model
Flat procedural Python (zero custom classes).

Two Modes (selectable via `--mode kazarlis` or `--mode gso` across all scripts):
  1. mode="kazarlis"  (Academic Theory Benchmark)
     - 10 thermal units, 40-bit chromosome (2^40 = 1.10e12), POP=100 x EPOCHS=30 = 3,000 evals.
     - Data: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II-III]
       + Malaysian Suruhanjaya Tenaga / TNB O&M proxies; District X (DF=1.170, LF=75.28%, UF=90.25%).
  2. mode="gso"       (Real Peninsular Malaysia Grid — Malaysia-Only Data)
     - 33 real TAAC 2024 stations (28,382.43 MW), 132-bit chromosome (2^132 = 5.44e39),
       POP=100 x EPOCHS=50 = 5,000 evals.
     - Data: Local GSO Malaysia CSVs (PowerStation.aspx, SystemDemand.aspx, CurrentGen.aspx,
       31 real days: 01 Nov - 01 Dec 2026) + Single Buyer / Suruhanjaya Tenaga RP4 (2025-2027)
       fuel tariffs & TNB fleet thermal efficiencies.
"""

import argparse
import collections
import csv
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIONS_CSV = os.path.join(BASE_DIR, "gso_power_stations_taac2024.csv")
DEMAND_CSV   = os.path.join(BASE_DIR, "SystemDemand(01-Nov-2026_to_01-Dec-2026).csv")
GEN_CSV      = os.path.join(BASE_DIR, "gso_currentgen_1month.csv")

# Official Malaysian RP4 (2025-2027) Fuel Prices (Single Buyer / Suruhanjaya Tenaga)
EXCHANGE_RM_USD     = 4.307
COAL_USD_MT         = 97.00
COAL_MMBTU_MT       = 21.83  # 5,500 kcal/kg GAR Malaysian coal grade
COAL_RM_MMBTU       = (COAL_USD_MT * EXCHANGE_RM_USD) / COAL_MMBTU_MT  # 19.138 RM/mmBTU
GAS_T1_RM_MMBTU     = 35.00  # Tier 1 regulated piped gas (<800 mmscfd)
GAS_T2_RM_MMBTU     = 46.00  # Tier 2 LNG / 13% Brent indexed gas (>800 mmscfd)
GAS_MID_RM_MMBTU    = 0.5 * (GAS_T1_RM_MMBTU + GAS_T2_RM_MMBTU)
RP4_BASE_GEN_RM_MWH = 324.20  # 32.42 sen/kWh RP4 base generation charge


def parse_mode(default="gso"):
    """Parse --mode {kazarlis, gso} CLI flag cleanly for any script."""
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument(
        "--mode",
        choices=("kazarlis", "gso"),
        default=default,
        help="Select dataset mode: 'kazarlis' (10-unit academic benchmark) or 'gso' (33-station real Malaysia grid).",
    )
    args = ap.parse_args()
    return args.mode


# ---------------------------------------------------------------------------
# 1. Mode A Loader: Kazarlis 10-Unit Academic Benchmark + District X
# ---------------------------------------------------------------------------
def _load_kazarlis_case():
    demand = (
        700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
        1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
        1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
    )
    solar = tuple(0.0 for _ in range(24))
    sector_max = {"Residential": 620.0, "Commercial": 560.0, "Industrial": 575.0}

    gen_short = tuple(f"Unit {i+1}" for i in range(10))
    gen_class = (
        "Coal-Base", "Coal-Base", "CCGT-Mid", "CCGT-Mid", "CCGT-Mid",
        "GT-Shldr", "GT-Shldr", "OCGT-Peak", "OCGT-Peak", "OCGT-Peak",
    )
    gen_fuel = (
        "Coal", "Coal", "Gas", "Gas", "Gas",
        "Gas", "Gas", "Gas", "Gas", "Gas",
    )
    p_min = (150.0, 150.0,  20.0,  20.0,  25.0,  20.0,  25.0,  10.0,  10.0,  10.0)
    p_max = (455.0, 455.0, 130.0, 130.0, 162.0,  80.0,  85.0,  55.0,  55.0,  55.0)
    p_span = tuple(p_max[i] - p_min[i] for i in range(10))
    a_fuel = (1000.0, 970.0, 700.0, 680.0, 450.0, 370.0, 480.0, 660.0, 665.0, 670.0)
    b_fuel = (16.19, 17.26, 16.60, 16.50, 19.70, 22.26, 27.74, 25.92, 27.27, 27.79)
    c_fuel = (0.00048, 0.00031, 0.00200, 0.00211, 0.00398,
              0.00712, 0.00079, 0.00413, 0.00222, 0.00173)
    su_rm  = (4500.0, 5000.0, 550.0, 560.0, 900.0, 170.0, 260.0, 30.0, 30.0, 30.0)
    vom    = (15.0, 15.0, 10.0, 10.0, 10.0, 12.0, 12.0, 14.0, 14.0, 14.0)
    labour = (450.0, 450.0, 280.0, 280.0, 280.0, 180.0, 180.0, 120.0, 120.0, 120.0)
    init_u = (1, 1, 0, 0, 0, 0, 0, 0, 0, 0)

    d_peak = max(demand)
    d_avg = sum(demand) / 24.0
    tot_cap = sum(p_max)

    day_profiles = {
        "District-X": {
            "demand": demand,
            "solar": solar,
            "net": demand,
            "coal_act": tuple(0.0 for _ in range(24)),
            "gas_act": tuple(0.0 for _ in range(24)),
            "hydro_act": tuple(0.0 for _ in range(24)),
        }
    }

    return {
        "mode": "kazarlis",
        "prefix": "kazarlis_",
        "title": "Academic Benchmark — 10-Unit Kazarlis (1996) + District X",
        "n_gen": 10,
        "hours": 24,
        "bits_per_gen": 4,
        "n_bits": 40,
        "gen_short": gen_short,
        "gen_class": gen_class,
        "gen_fuel": gen_fuel,
        "p_min": p_min,
        "p_max": p_max,
        "p_span": p_span,
        "a_fuel": a_fuel,
        "b_fuel": b_fuel,
        "c_fuel": c_fuel,
        "su_rm": su_rm,
        "vom": vom,
        "labour": labour,
        "init_u": init_u,  # Fixed t=0 unit state (matches Kazarlis benchmark)
        "is_coal": tuple(1 if f == "Coal" else 0 for f in gen_fuel),
        "is_hydro": tuple(0 for _ in range(10)),
        "is_gas": tuple(1 if f == "Gas" else 0 for f in gen_fuel),
        "_fix_on_h": tuple(a_fuel[i] + labour[i] for i in range(10)),
        "_lin_mwh": tuple(b_fuel[i] + vom[i] for i in range(10)),
        "total_dispatchable_mw": tot_cap,
        "total_taac_mw": tot_cap,
        "taac_solar_mw": 0.0,
        "taac_solar_count": 0,
        "d_cut_base_mw": 0.0,
        "d_cut_step_mw": 100.0,   # q in {0..15} -> 0..1500 MW = b_i * 1500 MW
        "d_cut_span_mw": 1500.0,
        "reserve_frac": 0.10,
        "hydro_daily_cap_mwh": None,
        "pen_blackout": 5000.0,
        "pen_reserve": 1500.0,
        "pen_waste": 25.0,
        "pen_spill": 2000.0,
        "pen_hydro_exc": 0.0,
        "all_days": ["District-X"],
        "day_profiles": day_profiles,
        "peak_day": "District-X",
        "low_day": "District-X",
        "train_days": ("District-X",),
        "has_real_gso": False,
        "manual_label": "Manual Guess 1",
        "manual_b": (0.00, 0.00, 0.60, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00),
        "manual_q": (0, 0, 9, 9, 10, 12, 13, 14, 14, 15),
        # Default algorithm hyperparameters & rubric sweeps
        "pop_size": 100,
        "epochs": 30,
        "keep_top": 10,
        "p_cross": 0.85,
        "p_mut": 0.05,
        "rho": 0.20,
        "q_deposit": 1.0e6,
        "tau_min": 0.05,
        "ga_pmut_sweep": (0.005, 0.02, 0.05, 0.10, 0.20),
        "aco_rho_sweep": (0.05, 0.10, 0.20, 0.40, 0.60),
        "cost_unit_div": 1.0,
        "cost_unit_lbl": "RM/day",
        "grid_stats": {
            "sector_max": sector_max,
            "peak_mw": d_peak,
            "avg_mw": d_avg,
            "df": sum(sector_max.values()) / d_peak,
            "lf": d_avg / d_peak,
            "uf": d_peak / tot_cap,
            "reserve_margin": (tot_cap - d_peak) / d_peak,
        },
        "source_footer": (
            "Data: Kazarlis et al. (1996) [Vaisakh & Srinivas 2011 Table 2; Sarjiya et al. 2015 Tables II-III] + Malaysian ST/TNB O&M Proxies (https://www.st.gov.my/)\n"
            "District X: DF = 1.170, LF = 75.28%, UF = 90.25% | Shared 40-bit Encoding (2^40 = 1.10e12) | Budget = 100 x 30 = 3,000 Evals"
        ),
    }


# ---------------------------------------------------------------------------
# 2. Mode B Loader: Real Peninsular Malaysia 33-Station GSO / TNB Grid
# ---------------------------------------------------------------------------
def _load_gso_case():
    with open(STATIONS_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    solar_cap_mw = 0.0
    solar_count = 0
    stations = []
    for r in rows:
        name = r["name"].strip()
        fuel = r["fuel"].strip()
        ptype = r["type"].strip()
        pmax = float(r["capacity_mw"])
        exp_yr = int(r["ppa_sla_expiry_year"].strip().split()[0])
        if fuel == "Solar":
            solar_cap_mw += pmax
            solar_count += 1
            continue

        # Malaysian fleet vintage classes & Single Buyer RP4 / ST / TNB parameters
        if fuel == "Coal":
            if exp_yr >= 2040:
                cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                    "Coal-USC", 8.5, COAL_RM_MMBTU, 18.0, 0.40, 150.0, 18.0, 1.2
                )
            else:
                cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                    "Coal-Sub", 9.5, COAL_RM_MMBTU, 22.0, 0.40, 160.0, 20.0, 1.3
                )
        elif fuel == "Water":
            cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                "Hydro", 0.0, 0.0, 6.0, 0.10, 5.0, 2.0, 0.6
            )
        elif ptype == "OCGT":
            cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                "Gas-OCGT", 10.2, GAS_T2_RM_MMBTU, 24.0, 0.20, 45.0, 25.0, 0.8
            )
        elif ptype == "Conventional Thermal":
            cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                "Gas-Conv", 9.2, GAS_T2_RM_MMBTU, 20.0, 0.35, 110.0, 22.0, 1.1
            )
        else:
            if exp_yr >= 2036:
                cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                    "CCGT-New", 6.5, GAS_T1_RM_MMBTU, 11.0, 0.35, 65.0, 14.0, 0.8
                )
            elif exp_yr >= 2026:
                cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                    "CCGT-Mid", 7.2, GAS_MID_RM_MMBTU, 14.0, 0.35, 75.0, 16.0, 0.9
                )
            else:
                cls, hr, fp, vom, pmf, su_mw, nl_mw, lab_mw = (
                    "CCGT-Old", 7.8, GAS_T2_RM_MMBTU, 16.0, 0.35, 80.0, 18.0, 1.0
                )

        b_fuel = hr * fp
        short = (
            name.replace(" Sdn Bhd", "")
                .replace(" Sdn. Bhd.", "")
                .replace(" Power Plant (Block 1, 2, 3)", "")
                .replace(" (under extension)", "")
                .replace(" Consortium", "")
                .replace(" Power Station", "")
        )
        if name == "Kapar Energy Ventures Sdn Bhd":
            short = "Kapar EV (Coal U3-U6)" if fuel == "Coal" else "Kapar EV (Gas Conv)"
        elif name == "S.J Tuanku Jaafar, Port Dickson":
            short = f"S.J Tuanku Jaafar ({ptype.split()[-1]})"
        elif name == "Southern Power Generation Sdn. Bhd. (SPGP)":
            short = "Southern Power Gen (SPGP)"
        elif name == "Kuala Langat Power Plant Sdn. Bhd. (KLPP)":
            short = "Kuala Langat PP (KLPP)"
        elif name == "Teknologi Tenaga Perlis Consortium Sdn Bhd":
            short = "Teknologi Tenaga Perlis"

        stations.append({
            "short": short, "fuel": fuel, "cls": cls,
            "pmax": pmax, "pmin": round(pmf * pmax, 2),
            "a_fuel": nl_mw * pmax, "b_fuel": b_fuel,
            "c_fuel": 0.004 * b_fuel / max(pmax, 1.0),
            "vom": vom, "labour": lab_mw * pmax, "su_rm": su_mw * pmax,
        })

    cls_rank = {
        "Coal-USC": 0, "Coal-Sub": 1, "Hydro": 2,
        "CCGT-New": 3, "CCGT-Mid": 4, "CCGT-Old": 5, "Gas-Conv": 6, "Gas-OCGT": 7,
    }
    stations.sort(key=lambda s: (cls_rank[s["cls"]], -s["pmax"], s["short"]))
    n_gen = len(stations)

    p_min  = tuple(s["pmin"]   for s in stations)
    p_max  = tuple(s["pmax"]   for s in stations)
    p_span = tuple(p_max[i] - p_min[i] for i in range(n_gen))
    a_fuel = tuple(s["a_fuel"] for s in stations)
    b_fuel = tuple(s["b_fuel"] for s in stations)
    c_fuel = tuple(s["c_fuel"] for s in stations)
    su_rm  = tuple(s["su_rm"]  for s in stations)
    vom    = tuple(s["vom"]    for s in stations)
    labour = tuple(s["labour"] for s in stations)
    gen_fuel = tuple(s["fuel"] for s in stations)
    tot_disp = sum(p_max)
    tot_taac = tot_disp + solar_cap_mw

    # Load 31-day real GSO telemetry
    dem_10m = []
    dem_hr = collections.defaultdict(list)
    with open(DEMAND_CSV, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            dt = datetime.strptime(r["DT"].strip(), "%d-%m-%y %H:%M")
            mw = float(r["MW"])
            dem_10m.append(mw)
            dem_hr[(dt.strftime("%Y-%m-%d"), dt.hour)].append(mw)

    gen_hr = collections.defaultdict(lambda: collections.defaultdict(list))
    fuel_max = {"Coal": 0.0, "Gas": 0.0, "CoGen": 0.0, "Oil": 0.0, "Hydro": 0.0, "Solar": 0.0, "Total_MW": 0.0}
    with open(GEN_CSV, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            day = r["DT"][:10]
            hr = int(r["DT"][11:13])
            for col in fuel_max:
                val = float(r[col])
                if val > fuel_max[col]:
                    fuel_max[col] = val
                gen_hr[(day, hr)][col].append(val)

    all_days = sorted({k[0] for k in gen_hr})
    profiles = {}
    for day in all_days:
        d_tot, d_sol, d_net, ca, ga, ha = [], [], [], [], [], []
        for hr in range(24):
            g = gen_hr[(day, hr)]
            gt  = sum(g["Total_MW"]) / len(g["Total_MW"])
            sol = sum(g["Solar"])    / len(g["Solar"])
            dm  = (sum(dem_hr[(day, hr)]) / len(dem_hr[(day, hr)])) if (day, hr) in dem_hr else gt
            d_tot.append(dm); d_sol.append(sol); d_net.append(dm - sol)
            ca.append(sum(g["Coal"]) / len(g["Coal"]))
            ga.append(sum(g["Gas"])  / len(g["Gas"]))
            ha.append(sum(g["Hydro"]) / len(g["Hydro"]))
        profiles[day] = {
            "demand": tuple(d_tot), "solar": tuple(d_sol), "net": tuple(d_net),
            "coal_act": tuple(ca), "gas_act": tuple(ga), "hydro_act": tuple(ha),
        }

    peak_day = max(all_days, key=lambda d: max(profiles[d]["demand"]))
    low_day  = min(all_days, key=lambda d: min(profiles[d]["net"]))
    m_pk = max(dem_10m)
    m_avg = sum(dem_10m) / len(dem_10m)
    sum_fp = sum(fuel_max[k] for k in ("Coal", "Gas", "Hydro", "Solar", "CoGen", "Oil"))
    pk_dem = profiles[peak_day]["demand"]

    # Merit-weighted full-load rates for Actual GSO operating cost benchmark
    def _wavg(sub):
        return sum((s["b_fuel"] + s["vom"] + (s["a_fuel"] + s["labour"]) / s["pmax"]) * s["pmax"] for s in sub) / sum(s["pmax"] for s in sub)

    gso_r_coal = _wavg([s for s in stations if s["fuel"] == "Coal"])
    gso_r_gas  = _wavg(sorted([s for s in stations if s["fuel"] == "Gas"], key=lambda s: s["b_fuel"] + s["vom"])[:9])
    gso_r_hyd  = _wavg([s for s in stations if s["fuel"] == "Water"])

    manual_q = (
        0, 0, 0, 0, 0, 0, 0, 0,
        10, 11, 12, 12, 13, 13,
        0, 0, 0, 0, 4,
        5, 7, 8, 9,
        15, 15, 15, 15, 15, 15, 15, 15,
        15, 15,
    )

    return {
        "mode": "gso",
        "prefix": "gso_",
        "title": "Real Peninsular Malaysia Grid — 33 TAAC 2024 Stations + Nov 2026 GSO Data",
        "n_gen": n_gen,
        "hours": 24,
        "bits_per_gen": 4,
        "n_bits": 4 * n_gen,
        "gen_short": tuple(s["short"] for s in stations),
        "gen_class": tuple(s["cls"] for s in stations),
        "gen_fuel": gen_fuel,
        "p_min": p_min,
        "p_max": p_max,
        "p_span": p_span,
        "a_fuel": a_fuel,
        "b_fuel": b_fuel,
        "c_fuel": c_fuel,
        "su_rm": su_rm,
        "vom": vom,
        "labour": labour,
        "init_u": None,  # Periodic steady-state daily boundary (inherits midnight state)
        "is_coal": tuple(1 if f == "Coal" else 0 for f in gen_fuel),
        "is_hydro": tuple(1 if f == "Water" else 0 for f in gen_fuel),
        "is_gas": tuple(1 if f == "Gas" else 0 for f in gen_fuel),
        "_fix_on_h": tuple(a_fuel[i] + labour[i] for i in range(n_gen)),
        "_lin_mwh": tuple(b_fuel[i] + vom[i] for i in range(n_gen)),
        "total_dispatchable_mw": tot_disp,
        "total_taac_mw": tot_taac,
        "taac_solar_mw": solar_cap_mw,
        "taac_solar_count": solar_count,
        "d_cut_base_mw": 12600.0,
        "d_cut_step_mw": 600.0,   # q=0 -> 12,600 (<12,698), q=15 -> 21,600 (>21,509)
        "d_cut_span_mw": 9000.0,
        "reserve_frac": 0.10,
        "hydro_daily_cap_mwh": 18000.0,
        "pen_blackout": 50000.0,
        "pen_reserve": 10000.0,
        "pen_waste": 50.0,
        "pen_spill": 20000.0,
        "pen_hydro_exc": 2000.0,
        "all_days": all_days,
        "day_profiles": profiles,
        "peak_day": peak_day,
        "low_day": low_day,
        "train_days": (low_day, peak_day),
        "has_real_gso": True,
        "gso_rates": (gso_r_coal, gso_r_gas, gso_r_hyd),
        "manual_label": "Manual Merit",
        "manual_q": manual_q,
        "manual_b": tuple(q / 15.0 for q in manual_q),
        "pop_size": 100,
        "epochs": 50,
        "keep_top": 10,
        "p_cross": 0.85,
        "p_mut": 0.025,
        "rho": 0.20,
        "q_deposit": 1.0e8,
        "tau_min": 0.05,
        "ga_pmut_sweep": (0.005, 0.015, 0.025, 0.050, 0.100),
        "aco_rho_sweep": (0.05, 0.10, 0.20, 0.40, 0.60),
        "cost_unit_div": 1.0e6,
        "cost_unit_lbl": "Million RM/day",
        "grid_stats": {
            "n_days": len(all_days),
            "start_day": all_days[0],
            "end_day": all_days[-1],
            "peak_mw": m_pk,
            "min_mw": min(dem_10m),
            "avg_mw": m_avg,
            "net_min_hr": min(min(profiles[d]["net"]) for d in all_days),
            "net_max_hr": max(max(profiles[d]["net"]) for d in all_days),
            "lf": m_avg / m_pk,
            "lf_peak_day": (sum(pk_dem) / 24.0) / max(pk_dem),
            "uf": m_pk / tot_disp,
            "uf_total": m_pk / tot_taac,
            "reserve_margin": (tot_disp - m_pk) / m_pk,
            "fuel_peaks": fuel_max,
            "sum_fuel_peaks": sum_fp,
            "df": sum_fp / fuel_max["Total_MW"],
        },
        "source_footer": (
            "Real Grid Data: GSO Malaysia (https://www.gso.org.my/SystemData/SystemDemand.aspx, CurrentGen.aspx, PowerStation.aspx — TAAC 2024 & Nov 2026)\n"
            "Malaysian Costs & Efficiency: Single Buyer / Suruhanjaya Tenaga RP4 (https://www.singlebuyer.com.my/, https://myenergystats.st.gov.my) & TNB (https://www.tnb.com.my/)"
        ),
    }


def load_case(mode="gso"):
    """Load either 'kazarlis' (10-unit academic benchmark) or 'gso' (33-station real Malaysia grid)."""
    if mode == "kazarlis":
        return _load_kazarlis_case()
    if mode == "gso":
        return _load_gso_case()
    raise ValueError(f"Unknown mode '{mode}'. Use 'kazarlis' or 'gso'.")


# ---------------------------------------------------------------------------
# 3. Shared Binary Decoding & 2-Level Equations (Identical for Both Modes!)
# ---------------------------------------------------------------------------
def decode_q(bits, C):
    n = C["n_gen"]
    return tuple(8*bits[4*i] + 4*bits[4*i+1] + 2*bits[4*i+2] + bits[4*i+3] for i in range(n))


def decode_b(bits, C):
    return tuple(q / 15.0 for q in decode_q(bits, C))


def b_to_dcut(b_vec, C):
    base, span = C["d_cut_base_mw"], C["d_cut_span_mw"]
    return tuple(base + span * b for b in b_vec)


def q_to_bits(q_vec):
    bits = []
    for q in q_vec:
        qi = int(q)
        bits.extend([(qi >> 3) & 1, (qi >> 2) & 1, (qi >> 1) & 1, qi & 1])
    return bits


def bits_to_str(bits, C):
    n = C["n_gen"]
    return " ".join("".join(str(b) for b in bits[4*i:4*i+4]) for i in range(n))


def schedule_equation(b_vec, C, d_net_24=None):
    """
    LEVEL 1 — Pure Heaviside Unit-Step Demand-Driven Scheduling Equation:
      D_cut,i = D_base + D_span * b_i
      u_i(t)  = u( D_net(t) - D_cut,i ) in {0, 1}
      alpha(t)= clip( [D_net(t) - sum u_i P_min,i] / [sum u_i(P_max,i - P_min,i)], 0, 1 )
      G_i(t)  = u_i(t) * [ P_min,i + alpha(t)*(P_max,i - P_min,i) ],   S(b,t) = sum G_i(t)
    """
    if d_net_24 is None:
        d_net_24 = C["day_profiles"][C["peak_day"]]["net"]

    n = C["n_gen"]
    hours = C["hours"]
    pmin, pmax, pspan = C["p_min"], C["p_max"], C["p_span"]
    rfrac = C["reserve_frac"]
    dcut = b_to_dcut(b_vec, C)

    u_mat, g_mat = [None]*hours, [None]*hours
    s_tot, cap_on, alpha_vec = [0.0]*hours, [0.0]*hours, [0.0]*hours
    unmet_mw, res_def_mw, waste_mw, spill_mw = [0.0]*hours, [0.0]*hours, [0.0]*hours, [0.0]*hours
    uptime_hrs = [0] * n

    for t in range(hours):
        dn = d_net_24[t]
        req = (1.0 + rfrac) * dn
        u_t = [1 if dn >= dcut[i] - 1e-12 else 0 for i in range(n)]
        spmin = spmax = 0.0
        for i in range(n):
            if u_t[i]:
                spmin += pmin[i]
                spmax += pmax[i]
                uptime_hrs[i] += 1

        sp = spmax - spmin
        if sp > 1e-9:
            alpha = (dn - spmin) / sp
            if alpha < 0.0:
                alpha = 0.0
            elif alpha > 1.0:
                alpha = 1.0
        else:
            alpha = 0.0

        g_t = [(pmin[i] + alpha * pspan[i]) if u_t[i] else 0.0 for i in range(n)]
        st = sum(g_t)
        u_mat[t], g_mat[t] = u_t, g_t
        s_tot[t], cap_on[t], alpha_vec[t] = st, spmax, alpha

        if st < dn:
            unmet_mw[t] = dn - st
        elif st > dn:
            spill_mw[t] = st - dn
        if spmax < req:
            res_def_mw[t] = req - spmax
        else:
            waste_mw[t] = spmax - req

    return u_mat, g_mat, s_tot, cap_on, alpha_vec, unmet_mw, res_def_mw, waste_mw, spill_mw, uptime_hrs


def total_cost_rm(b_vec, C, day=None, full=False):
    """LEVEL 2 — Monolithic Daily Cost Function in Ringgit Malaysia (RM/day)."""
    if day is None:
        day = C["peak_day"]
    d_net_24 = C["day_profiles"][day]["net"]
    n = C["n_gen"]
    pmin, pmax, pspan = C["p_min"], C["p_max"], C["p_span"]
    cf, su = C["c_fuel"], C["su_rm"]
    fix_h, lin_m = C["_fix_on_h"], C["_lin_mwh"]
    is_hyd = C["is_hydro"]
    hcap = C["hydro_daily_cap_mwh"]

    if not full:
        base, span = C["d_cut_base_mw"], C["d_cut_span_mw"]
        dcut = [base + span * b for b in b_vec]
        c_op = c_su = unmet = rdef = waste = spill = hyd = 0.0
        if C["init_u"] is not None:
            prev_on = [bool(x) for x in C["init_u"]]
        else:
            d0 = d_net_24[0]
            prev_on = [d0 >= dc - 1e-12 for dc in dcut]
        r_mult = 1.0 + C["reserve_frac"]
        for dn in d_net_24:
            req = r_mult * dn
            spmin = spmax = 0.0
            cur_on = [dn >= dc - 1e-12 for dc in dcut]
            for i in range(n):
                if cur_on[i]:
                    spmin += pmin[i]
                    spmax += pmax[i]
            sp = spmax - spmin
            alpha = (dn - spmin) / sp if sp > 1e-9 else 0.0
            if alpha < 0.0:
                alpha = 0.0
            elif alpha > 1.0:
                alpha = 1.0
            st = 0.0
            for i in range(n):
                if cur_on[i]:
                    pg = pmin[i] + alpha * pspan[i]
                    st += pg
                    c_op += fix_h[i] + lin_m[i] * pg + cf[i] * pg * pg
                    if not prev_on[i]:
                        c_su += su[i]
                    if is_hyd[i]:
                        hyd += pg
            prev_on = cur_on
            if st < dn:
                unmet += dn - st
            elif st > dn:
                spill += st - dn
            if spmax < req:
                rdef += req - spmax
            else:
                waste += spmax - req
        hyd_exc = (hyd - hcap) if (hcap is not None and hyd > hcap) else 0.0
        c_pen = (
            C["pen_blackout"] * unmet
            + C["pen_reserve"] * rdef
            + C["pen_waste"] * waste
            + C["pen_spill"] * spill
            + C["pen_hydro_exc"] * hyd_exc
        )
        return c_op + c_su + c_pen

    u_mat, g_mat, s_tot, cap_on, alpha_vec, unmet_mw, res_def_mw, waste_mw, spill_mw, uptime_hrs = (
        schedule_equation(b_vec, C, d_net_24)
    )
    af, bf, vom, lab = C["a_fuel"], C["b_fuel"], C["vom"], C["labour"]
    is_coal = C["is_coal"]
    c_fuel = c_su = c_maint = c_labour = 0.0
    coal_mwh = gas_mwh = hydro_mwh = 0.0
    coal_hr, gas_hr, hydro_hr = [0.0]*24, [0.0]*24, [0.0]*24
    prev = C["init_u"] if C["init_u"] is not None else u_mat[0]

    for t in range(24):
        u_t, g_t = u_mat[t], g_mat[t]
        for i in range(n):
            if u_t[i]:
                pg = g_t[i]
                c_fuel   += af[i] + bf[i] * pg + cf[i] * pg * pg
                c_maint  += vom[i] * pg
                c_labour += lab[i]
                if prev[i] == 0:
                    c_su += su[i]
                if is_coal[i]:
                    coal_mwh += pg; coal_hr[t] += pg
                elif is_hyd[i]:
                    hydro_mwh += pg; hydro_hr[t] += pg
                else:
                    gas_mwh += pg; gas_hr[t] += pg
        prev = u_t

    tot_unmet = sum(unmet_mw)
    tot_rdef  = sum(res_def_mw)
    tot_waste = sum(waste_mw)
    tot_spill = sum(spill_mw)
    hyd_exc   = max(0.0, hydro_mwh - hcap) if hcap is not None else 0.0
    c_pen = (
        C["pen_blackout"] * tot_unmet
        + C["pen_reserve"] * tot_rdef
        + C["pen_waste"] * tot_waste
        + C["pen_spill"] * tot_spill
        + C["pen_hydro_exc"] * hyd_exc
    )
    c_op = c_fuel + c_su + c_maint + c_labour
    return {
        "day": day, "total_rm": c_op + c_pen, "operating_rm": c_op,
        "fuel_rm": c_fuel, "startup_rm": c_su, "maint_rm": c_maint,
        "labour_rm": c_labour, "penalty_rm": c_pen,
        "unmet_mwh": tot_unmet, "res_def_mwh": tot_rdef,
        "waste_cap_mwh": tot_waste, "spill_mwh": tot_spill, "hydro_exc_mwh": hyd_exc,
        "coal_mwh": coal_mwh, "gas_mwh": gas_mwh, "hydro_mwh": hydro_mwh,
        "solar_mwh": sum(C["day_profiles"][day]["solar"]),
        "coal_hr": coal_hr, "gas_hr": gas_hr, "hydro_hr": hydro_hr,
        "total_uptime_h": sum(uptime_hrs), "uptime_hrs": uptime_hrs,
        "feasible": (tot_unmet <= 1e-6 and tot_rdef <= 1e-6 and tot_spill <= 1e-6),
        "zero_blackout": (tot_unmet <= 1e-6),
        "u_mat": u_mat, "g_mat": g_mat, "s_tot": s_tot, "cap_on": cap_on, "alpha_vec": alpha_vec,
    }


def evaluate_training_rm(b_vec, C):
    td = C["train_days"]
    return sum(total_cost_rm(b_vec, C, day=d) for d in td) / float(len(td))


def evaluate_all_days_rm(b_vec, C):
    per_day = [total_cost_rm(b_vec, C, day=d, full=True) for d in C["all_days"]]
    n = float(len(per_day))
    return {
        "per_day": per_day,
        "mean_total_rm": sum(r["total_rm"] for r in per_day) / n,
        "mean_operating_rm": sum(r["operating_rm"] for r in per_day) / n,
        "mean_waste_mwh": sum(r["waste_cap_mwh"] for r in per_day) / n,
        "zero_blackout_days": sum(1 for r in per_day if r["zero_blackout"]),
        "strict_feasible_days": sum(1 for r in per_day if r["feasible"]),
    }


def actual_gso_operating_rm(C, day=None):
    if not C["has_real_gso"]:
        return None
    if day is None:
        day = C["peak_day"]
    p = C["day_profiles"][day]
    rc, rg, rh = C["gso_rates"]
    cm, gm, hm, sm = sum(p["coal_act"]), sum(p["gas_act"]), sum(p["hydro_act"]), sum(p["solar"])
    return {"day": day, "operating_rm": cm*rc + gm*rg + hm*rh, "coal_mwh": cm, "gas_mwh": gm, "hydro_mwh": hm, "solar_mwh": sm}
