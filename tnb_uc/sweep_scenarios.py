"""
sweep_scenarios.py — Stage 1: Grid Power Factors + Manual Scenario Sweeps (2 Modes)
Usage:
  python3 tnb_uc/sweep_scenarios.py --mode kazarlis   -> kazarlis_scenarios.csv
  python3 tnb_uc/sweep_scenarios.py --mode gso        -> gso_scenarios.csv
"""

import csv
import os
from uc_model import (
    BASE_DIR,
    COAL_RM_MMBTU,
    GAS_T1_RM_MMBTU,
    GAS_T2_RM_MMBTU,
    RP4_BASE_GEN_RM_MWH,
    actual_gso_operating_rm,
    evaluate_all_days_rm,
    evaluate_training_rm,
    load_case,
    parse_mode,
    total_cost_rm,
)


def print_grid_and_equations(C):
    gs = C["grid_stats"]
    print("=" * 106)
    print(f"MODE = '{C['mode'].upper()}' | {C['title']}")
    print("=" * 106)
    if C["mode"] == "kazarlis":
        print("  Sources: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II-III] + Malaysian ST/TNB O&M proxies")
        print(f"  District X Sub-Sectors : {gs['sector_max']} (Sum = {sum(gs['sector_max'].values()):.0f} MW)")
        print(f"  Simultaneous Peak Load : {gs['peak_mw']:.1f} MW | 24h Avg: {gs['avg_mw']:.2f} MW | Installed Cap: {C['total_dispatchable_mw']:.1f} MW (10 units)")
        print(f"  Diversity Factor (DF)  : {gs['df']:.3f} | Load Factor (LF): {100*gs['lf']:.2f}% | Utilization (UF): {100*gs['uf']:.2f}%")
    else:
        print("  Sources (100% Malaysia Only):")
        print("    * GSO Malaysia    : PowerStation.aspx (TAAC 2024), SystemDemand.aspx, CurrentGen.aspx (01 Nov - 01 Dec 2026)")
        print("    * Single Buyer/ST : https://www.singlebuyer.com.my/ , https://myenergystats.st.gov.my , https://www.tnb.com.my/")
        print(f"      RP4 Fuel Rates  : Coal ACP=RM {COAL_RM_MMBTU:.2f}/mmBTU | Gas T1=RM {GAS_T1_RM_MMBTU:.2f} | Gas T2=RM {GAS_T2_RM_MMBTU:.2f}/mmBTU | Base Gen=RM {RP4_BASE_GEN_RM_MWH:.2f}/MWh")
        print(f"  Installed Fleet     : {C['n_gen']} dispatchable = {C['total_dispatchable_mw']:,.2f} MW (+ {C['taac_solar_count']} Solar = {C['taac_solar_mw']:,.2f} MW)")
        print(f"  31-Day Demand       : Peak {gs['peak_mw']:,.1f} MW ({C['peak_day']}) | Min {gs['min_mw']:,.1f} MW | Avg {gs['avg_mw']:,.1f} MW")
        print(f"  Measured Factors    : DF = {gs['df']:.3f} | Monthly LF = {100*gs['lf']:.2f}% (Peak-Day {100*gs['lf_peak_day']:.2f}%) | UF = {100*gs['uf']:.2f}% | ResMargin = {100*gs['reserve_margin']:.2f}%")

    print(f"\n=== {C['n_gen']}-UNIT FLEET & RM COST RATES ===")
    print(f"{'ID':>3s} {'Station':30s} {'Class':9s} {'Pmin':>6s} {'Pmax':>7s} {'a(RM/h)':>8s} {'b(RM/MWh)':>9s} {'VOM':>5s} {'Lab/h':>7s} {'SU(RM)':>9s}")
    print("-" * 106)
    for i in range(C["n_gen"]):
        print(
            f"G{i+1:02d} {C['gen_short'][i][:30]:30s} {C['gen_class'][i]:9s} "
            f"{C['p_min'][i]:6.1f} {C['p_max'][i]:7.1f} {C['a_fuel'][i]:8.0f} {C['b_fuel'][i]:9.2f} "
            f"{C['vom'][i]:5.1f} {C['labour'][i]:7.0f} {C['su_rm'][i]:9.0f}"
        )

    print("\n=== EXPLICIT 2-LEVEL HEAVISIDE UNIT-STEP EQUATIONS ===")
    print(f"  Encoding ({C['n_bits']}-bit, 2^{C['n_bits']}={2**C['n_bits']:.2e}): q_i = 8b3+4b2+2b1+b0 in {{0..15}}, b_i = q_i/15")
    print(f"    D_cut,i = {C['d_cut_base_mw']:,.0f} + {C['d_cut_span_mw']:,.0f} * b_i = {C['d_cut_base_mw']:,.0f} + {C['d_cut_step_mw']:.0f} * q_i  [MW]")
    print("  Level 1: u_i(t) = u(D_net(t) - D_cut,i),  G_i(t) = u_i(t)*[P_min,i + alpha(t)*(P_max,i - P_min,i)],  S(b,t) = sum G_i(t)")
    h_str = f" + {C['pen_hydro_exc']:,.0f}*max(0, E_hydro-{C['hydro_daily_cap_mwh']:,.0f})" if C["hydro_daily_cap_mwh"] else ""
    print(f"  Level 2: C_RM(b) = sum[Fuel + SU + VOM*G + Lab*u] + {C['pen_blackout']:,.0f}*Unmet + {C['pen_reserve']:,.0f}*ResDef + {C['pen_waste']:,.0f}*Waste + {C['pen_spill']:,.0f}*Spill{h_str}")


def main():
    mode = parse_mode()
    C = load_case(mode)
    print_grid_and_equations(C)

    n = C["n_gen"]
    if mode == "kazarlis":
        scenarios = [
            ("All always ON (b=0.0)",   tuple(0.0 for _ in range(n))),
            ("All mid cut-in (b=0.5)",  tuple(0.5 for _ in range(n))),
            ("All high cut-in (b=0.8)", tuple(0.8 for _ in range(n))),
            ("Base+Mid+Peak guess 1",   C["manual_b"]),
            ("Base+Mid+Peak guess 2",   (0.00, 0.00, 0.53, 0.60, 0.67, 0.80, 0.87, 0.87, 0.93, 1.00)),
            ("Cheaper-first ramp",      (0.00, 0.00, 0.53, 0.53, 0.73, 0.80, 0.93, 0.87, 0.93, 1.00)),
            ("Only Base ON (blackout)", (0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)),
        ]
    else:
        scenarios = [
            ("All-ON (q=0, 12.6 GW)",          tuple(0.0 for _ in range(n))),
            ("All Mid Cut-In (q=7, 16.8 GW)",  tuple(7.0 / 15.0 for _ in range(n))),
            ("All High Cut-In (q=12, 19.8 GW)",tuple(12.0 / 15.0 for _ in range(n))),
            ("Coal-Only (Blackout)",           tuple(0.0 if C["gen_fuel"][i] == "Coal" else 1.0 for i in range(n))),
            ("Coal+Hydro Only (Blackout)",     tuple(0.0 if C["gen_fuel"][i] in ("Coal", "Water") else 1.0 for i in range(n))),
            ("Manual Merit Guess (33-unit)",   C["manual_b"]),
        ]

    div = C["cost_unit_div"]
    unit = "M RM" if div > 1 else "RM"
    print(f"\n=== ARBITRARY SCENARIO SWEEP (NO OPTIMIZER YET — {unit}/DAY) ===")
    print(f"{'Scenario':32s} | {'Train':>11s} | {'Fuel':>9s} {'Maint':>9s} {'Lab':>8s} {'SU':>8s} | {'UpHrs':>5s} {'Waste':>8s} {'Unmet':>7s} {'ResDef':>7s} | {'PeakTotal':>12s}")
    print("-" * 126)

    rows = []
    for name, b_vec in scenarios:
        tr = evaluate_training_rm(b_vec, C)
        pk = total_cost_rm(b_vec, C, day=C["peak_day"], full=True)
        v_all = evaluate_all_days_rm(b_vec, C)
        fmt = ".2f" if div > 1 else ",.2f"
        print(
            f"{name:32s} | {format(tr/div, fmt):>11s} | {pk['fuel_rm']/div:9.2f} {pk['maint_rm']/div:9.2f} "
            f"{pk['labour_rm']/div:8.2f} {pk['startup_rm']/div:8.2f} | {pk['total_uptime_h']:5d} "
            f"{pk['waste_cap_mwh']:8.0f} {pk['unmet_mwh']:7.0f} {pk['res_def_mwh']:7.0f} | {format(pk['total_rm']/div, fmt):>12s}"
        )
        rows.append({
            "scenario": name,
            "train_rm_day": round(tr, 2),
            "peak_operating_rm": round(pk["operating_rm"], 2),
            "peak_total_rm": round(pk["total_rm"], 2),
            "peak_fuel_rm": round(pk["fuel_rm"], 2),
            "peak_maint_rm": round(pk["maint_rm"], 2),
            "peak_labour_rm": round(pk["labour_rm"], 2),
            "peak_startup_rm": round(pk["startup_rm"], 2),
            "peak_penalty_rm": round(pk["penalty_rm"], 2),
            "peak_unmet_mwh": round(pk["unmet_mwh"], 2),
            "peak_res_def_mwh": round(pk["res_def_mwh"], 2),
            "peak_waste_cap_mwh": round(pk["waste_cap_mwh"], 2),
            "peak_hydro_mwh": round(pk["hydro_mwh"], 2),
            "month31_mean_total_rm": round(v_all["mean_total_rm"], 2),
            "month31_zero_blackout_days": v_all["zero_blackout_days"],
        })

    if C["has_real_gso"]:
        gso_pk = actual_gso_operating_rm(C, C["peak_day"])
        print("-" * 126)
        print(f"{'Actual GSO Historical (Est. Op)':32s} | {'(Ref)':>11s} | PeakOp = RM {gso_pk['operating_rm']/1e6:.2f}M/d (Coal {gso_pk['coal_mwh']/1e3:.1f}, Gas {gso_pk['gas_mwh']/1e3:.1f}, Hydro {gso_pk['hydro_mwh']/1e3:.1f} GWh)")

    out_csv = os.path.join(BASE_DIR, f"{C['prefix']}scenarios.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
