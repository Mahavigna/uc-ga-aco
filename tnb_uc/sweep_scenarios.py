"""
sweep_scenarios.py — Stage 1: District X Power Factors + Arbitrary Manual b Sweeps (NO GA/ACO)
Prints everything cleanly to terminal and saves tnb_uc/scenarios.csv.
"""

import csv
import os
from uc_model import (
    D_AVG, D_PEAK, DIVERSITY_FACTOR, LOAD_FACTOR, UTILIZATION_FACTOR,
    TOTAL_INSTALLED_MW, SECTOR_MAX_MW, total_cost_rm,
)

OUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenarios.csv")

print("=== DISTRICT X / TNB SAMPLE NODE DEMAND FACTORS ===")
print(f"  Sub-sector max demands : {SECTOR_MAX_MW}  (Sum = {sum(SECTOR_MAX_MW.values()):.0f} MW)")
print(f"  Simultaneous Peak Load : {D_PEAK:.1f} MW  |  24h Avg Load: {D_AVG:.2f} MW")
print(f"  Total Installed Cap    : {TOTAL_INSTALLED_MW:.1f} MW (10 thermal units)")
print(f"  Diversity Factor (DF)  : {DIVERSITY_FACTOR:.3f}")
print(f"  Load Factor (LF)       : {LOAD_FACTOR*100:.2f}%")
print(f"  Utilization Factor (UF): {UTILIZATION_FACTOR*100:.2f}%")
print("\n=== EQUATIONS EVALUATED (STANDARD EE UNIT-STEP FORM) ===")
print("  Unit step: u(x) = 1 if x >= 0 else 0,   Cut-in demand: D_cut_i = b_i * 1500 MW")
print("  G_i(t) = u(D(t) - D_cut_i) * [Pmin_i + alpha(t)*(Pmax_i - Pmin_i)],   S(b,t) = sum_{i=1..10} G_i(t)")
print("  alpha(t) = clip((D(t) - sum(u_i*Pmin_i)) / sum(u_i*(Pmax_i - Pmin_i)), 0, 1)")
print("  C_RM(b) = sum_{t,i}[Fuel + SU + VOM*G_i + Lab*u_i] + 5000*Unmet + 1500*ResDef + 25*Waste + 2000*Spill")

# Arbitrary manual threshold vectors b = (b1..b10) to see how scheduling thresholds affect RM cost
SCENARIOS = [
    ("All always ON (b=0.0)",   (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00)),
    ("All mid cut-in (b=0.5)",  (0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50)),
    ("All high cut-in (b=0.8)", (0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80)),
    ("Base+Mid+Peak guess 1",   (0.00, 0.00, 0.60, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)),
    ("Base+Mid+Peak guess 2",   (0.00, 0.00, 0.53, 0.60, 0.67, 0.80, 0.87, 0.87, 0.93, 1.00)),
    ("Cheaper-first ramp",      (0.00, 0.00, 0.53, 0.53, 0.73, 0.80, 0.93, 0.87, 0.93, 1.00)),
    ("Only Base ON (blackout)", (0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)),
]

print("\n=== ARBITRARY SCENARIO SWEEP (NO OPTIMIZER YET) ===")
print(f"{'Scenario':<24} | {'Fuel(RM)':>9} {'Maint(RM)':>9} {'Lab(RM)':>8} {'SU(RM)':>6} "
      f"| {'UpHrs':>5} {'WasteMW':>7} {'Unmet':>6} {'ResDef':>6} | {'Total RM':>12}")
print("-" * 112)

rows = []
for name, b_vec in SCENARIOS:
    inf = total_cost_rm(b_vec, full=True)
    print(f"{name:<24} | {inf['fuel_rm']:9.0f} {inf['maint_rm']:9.0f} {inf['labour_rm']:8.0f} "
          f"{inf['startup_rm']:6.0f} | {inf['total_uptime_h']:5d} {inf['waste_cap_mwh']:7.0f} "
          f"{inf['unmet_mwh']:6.0f} {inf['res_def_mwh']:6.0f} | {inf['total_rm']:12,.2f}")
    rows.append({
        "scenario": name,
        **{f"b{i+1}": round(b_vec[i], 4) for i in range(10)},
        "fuel_rm": round(inf["fuel_rm"], 2),
        "maint_rm": round(inf["maint_rm"], 2),
        "labour_rm": round(inf["labour_rm"], 2),
        "startup_rm": round(inf["startup_rm"], 2),
        "operating_rm": round(inf["operating_rm"], 2),
        "penalty_rm": round(inf["penalty_rm"], 2),
        "total_rm": round(inf["total_rm"], 2),
        "total_uptime_h": inf["total_uptime_h"],
        "waste_cap_mwh": round(inf["waste_cap_mwh"], 1),
        "unmet_mwh": round(inf["unmet_mwh"], 1),
        "res_def_mwh": round(inf["res_def_mwh"], 1),
        "feasible": inf["feasible"],
    })

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"\nSaved -> {OUT_CSV}")
