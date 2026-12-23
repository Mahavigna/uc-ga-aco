"""
plot_multi_seed.py — Stage 3: Unified 20-Seed Rubric Figures for Both Modes (Reads Strictly from CSVs)
Usage:
  python3 tnb_uc/plot_multi_seed.py --mode kazarlis   -> kazarlis_stage3_plot1..5.png
  python3 tnb_uc/plot_multi_seed.py --mode gso        -> gso_stage3_plot1..5.png
"""

import csv
import os
import matplotlib

if os.environ.get("HEADLESS", "0") == "1":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from uc_model import BASE_DIR, load_case, parse_mode

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11.8, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8, "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.default": "regular",
})


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def add_footer(fig, C, y=0.012, fontsize=7.6):
    fig.text(0.5, y, C["source_footer"], ha="center", va="bottom", fontsize=fontsize, color="#475569")


def main():
    mode = parse_mode()
    C = load_case(mode)
    pref = C["prefix"]
    n, nb = C["n_gen"], C["n_bits"]
    is_gso = C["has_real_gso"]
    div = 1e6 if is_gso else 1e3
    unit = "Million RM/day" if is_gso else "Thousand RM/day (kRM)"
    usym = "M" if is_gso else "k"
    man_lbl = C["manual_label"]
    budget = C["pop_size"] * C["epochs"]

    per_seed  = load_csv(os.path.join(BASE_DIR, f"{pref}stage3_per_seed.csv"))
    conv      = load_csv(os.path.join(BASE_DIR, f"{pref}stage3_convergence.csv"))
    param_ga  = load_csv(os.path.join(BASE_DIR, f"{pref}stage3_param_ga.csv"))
    param_aco = load_csv(os.path.join(BASE_DIR, f"{pref}stage3_param_aco.csv"))
    best20    = {r["method"]: r for r in load_csv(os.path.join(BASE_DIR, f"{pref}stage3_best20_summary.csv"))}

    allon_tr = float(best20["All-ON"]["train_rm_day"]) / div
    man_tr   = float(best20[man_lbl]["train_rm_day"]) / div
    saved = []

    # ------------------------------------------------------------------
    # STAGE 3 PLOT 1: 20-Seed Averaged Convergence Curves
    # ------------------------------------------------------------------
    evals = np.array([int(r["evals"]) for r in conv])
    rm = np.array([float(r["random_mean_rm"]) / div for r in conv])
    rs = np.array([float(r["random_std_rm"]) / div for r in conv])
    gm = np.array([float(r["ga_mean_rm"]) / div for r in conv])
    gs = np.array([float(r["ga_std_rm"]) / div for r in conv])
    am = np.array([float(r["aco_mean_rm"]) / div for r in conv])
    a_s = np.array([float(r["aco_std_rm"]) / div for r in conv])

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(evals, rm, color="#64748b", ls="--", lw=1.9,
            label=f"Random {nb}-bit Mean (RM {rm[-1]:.1f}{usym} $\\pm$ {rs[-1]:.1f}{usym})")
    ax.fill_between(evals, np.maximum(rm - rs, 50.0), rm + rs, color="#94a3b8", alpha=0.18)
    ax.plot(evals, gm, color="#1d4ed8", lw=2.5, marker="o", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"GA Mean (RM {gm[-1]:.2f}{usym} $\\pm$ {gs[-1]:.2f}{usym})")
    ax.fill_between(evals, np.maximum(gm - gs, 50.0), gm + gs, color="#3b82f6", alpha=0.20)
    ax.plot(evals, am, color="#dc2626", lw=2.5, marker="s", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"ACO Mean (RM {am[-1]:.2f}{usym} $\\pm$ {a_s[-1]:.2f}{usym})")
    ax.fill_between(evals, np.maximum(am - a_s, 50.0), am + a_s, color="#ef4444", alpha=0.20)
    ax.axhline(allon_tr, color="#475569", ls="-.", lw=1.4, label=f"All-ON Baseline (RM {allon_tr:.2f}{usym})")
    ax.axhline(man_tr, color="#15803d", ls="--", lw=1.5, label=f"{man_lbl} (RM {man_tr:.2f}{usym})")

    if is_gso:
        ax.set_yscale("log")
        ax.set_ylim(85, 2600)
        ax.set_yticks([90, 100, 120, 150, 200, 300, 500, 1000, 2000])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.annotate(
            f"20-Seed Mean @ {budget:,} Evals:\nACO: RM {am[-1]:.2f}M/day\nGA : RM {gm[-1]:.2f}M/day\nAll-ON: RM {allon_tr:.2f}M/day",
            xy=(evals[-1], am[-1]), xytext=(3150, 220),
            bbox=dict(boxstyle="round,pad=0.38", fc="#fffbeb", ec="#d97706", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3), fontsize=8.7, fontweight="bold",
        )
    else:
        ax.set_ylim(1020, 1380)
        ax.annotate(
            f"20-Seed Mean @ {budget:,} Evals:\nACO: RM {am[-1]:.1f}k/day\nGA : RM {gm[-1]:.1f}k/day\nRand: RM {rm[-1]:.1f}k/day",
            xy=(evals[-1], am[-1]), xytext=(1850, 1185),
            bbox=dict(boxstyle="round,pad=0.38", fc="#fffbeb", ec="#d97706", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3), fontsize=8.7, fontweight="bold",
        )

    ax.set_xlabel(f"Fitness Evaluations (Population {C['pop_size']} $\\times$ {C['epochs']} Epochs, Averaged Across 20 Seeds)")
    ax.set_ylabel(f"Best Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit}" + (", log scale)" if is_gso else ")"))
    ax.set_title(
        f"Stage 3 Convergence Curves Averaged Across 20 Seeds [{mode.upper()}] (Mean $\\pm$ 1 Std)\n"
        f"{C['title']} ({nb}-Bit Encoding)"
    )
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8.6)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}stage3_plot1_convergence_20seeds.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # STAGE 3 PLOT 2: 20-Seed Final Cost Distribution Boxplot
    # ------------------------------------------------------------------
    r_vals = np.array([float(r["random_rm"]) / div for r in per_seed])
    g_vals = np.array([float(r["ga_rm"]) / div for r in per_seed])
    a_vals = np.array([float(r["aco_rm"]) / div for r in per_seed])
    ga_wins  = sum(1 for r in per_seed if r["winner_ga_vs_aco"] == "GA")
    aco_wins = sum(1 for r in per_seed if r["winner_ga_vs_aco"] == "ACO")

    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    rng_j = np.random.default_rng(42)
    if is_gso:
        data_bp = [g_vals, a_vals]
        pos_bp  = [1, 2]
        cols_bp = ["#93c5fd", "#fca5a5"]
        sc_cols = ["#1d4ed8", "#dc2626"]
        x_lbls  = [
            f"GA ($p_{{\\mathrm{{mut}}}}={C['p_mut']}$)\nBest {np.min(g_vals):.2f}M | Mean {np.mean(g_vals):.2f}M\nStd {np.std(g_vals, ddof=1):.2f}M | Wins {ga_wins}/20",
            f"ACO ($\\rho={C['rho']}$)\nBest {np.min(a_vals):.2f}M | Mean {np.mean(a_vals):.2f}M\nStd {np.std(a_vals, ddof=1):.2f}M | Wins {aco_wins}/20",
        ]
    else:
        data_bp = [r_vals, g_vals, a_vals]
        pos_bp  = [1, 2, 3]
        cols_bp = ["#cbd5e1", "#93c5fd", "#fca5a5"]
        sc_cols = ["#475569", "#1d4ed8", "#dc2626"]
        x_lbls  = [
            f"Random {nb}-bit\nBest {np.min(r_vals):.1f}k | Mean {np.mean(r_vals):.1f}k\nStd {np.std(r_vals, ddof=1):.1f}k",
            f"GA ($p_{{\\mathrm{{mut}}}}={C['p_mut']}$)\nBest {np.min(g_vals):.1f}k | Mean {np.mean(g_vals):.1f}k\nStd {np.std(g_vals, ddof=1):.1f}k | Wins {ga_wins}/20",
            f"ACO ($\\rho={C['rho']}$)\nBest {np.min(a_vals):.1f}k | Mean {np.mean(a_vals):.1f}k\nStd {np.std(a_vals, ddof=1):.1f}k | Wins {aco_wins}/20",
        ]

    bp = ax.boxplot(
        data_bp, positions=pos_bp, widths=0.42, patch_artist=True, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#0f172a", markersize=6.5),
        medianprops=dict(color="#0f172a", lw=2.0),
    )
    for patch, col in zip(bp["boxes"], cols_bp):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    for px, vals, sc in zip(pos_bp, data_bp, sc_cols):
        ax.scatter(px + rng_j.uniform(-0.12, 0.12, len(vals)), vals, color=sc, alpha=0.85, s=34, zorder=4)

    ax.axhline(man_tr, color="#15803d", ls="--", lw=1.6, label=f"{man_lbl} (RM {man_tr:.2f}{usym}/day)")
    ymin = min(np.min(v) for v in data_bp) - (1.2 if is_gso else 12)
    ymax = max(max(np.max(v) for v in data_bp), man_tr) + (2.8 if is_gso else 18)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(pos_bp); ax.set_xticklabels(x_lbls)
    ax.set_ylabel(f"Final Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit})")
    ax.set_title(
        f"Stage 3 Distribution of Final Best Costs Across 20 Independent Seeds [{mode.upper()}]\n"
        f"Head-to-Head ({budget:,} Evals, {nb} Bits): ACO Wins {aco_wins}/20, GA Wins {ga_wins}/20"
    )
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left" if is_gso else "upper right", framealpha=0.95)

    if is_gso:
        info_txt = (
            f"Off-Scale Baselines (Excluded to Preserve Zoom):\n"
            f"  • All-ON (33 units 24h): RM {allon_tr:.2f}M/day\n"
            f"  • Random {nb}-bit (20 seeds): Mean RM {np.mean(r_vals):.1f}M/day\n"
            f"    (Best RM {np.min(r_vals):.1f}M, Std RM {np.std(r_vals, ddof=1):.1f}M)"
        )
        ax.text(0.98, 0.96, info_txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#94a3b8", lw=1.0))
    else:
        ax.text(0.98, 0.85, f"All-ON Baseline (off-scale): RM {allon_tr:.1f}k/day",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=1.0))

    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.21)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}stage3_plot2_final_boxplot_20seeds.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # STAGE 3 PLOT 3: Parameter Study A — GA Mutation Rate p_mut
    # ------------------------------------------------------------------
    pms  = [float(r["p_mut"]) for r in param_ga]
    gm_p = np.array([float(r["mean_rm"]) / div for r in param_ga])
    gs_p = np.array([float(r["std_rm"]) / div for r in param_ga])
    gb_p = np.array([float(r["best_rm"]) / div for r in param_ga])
    best_ga_idx = int(np.argmin(gm_p))
    aco_def_mean = float(np.mean(a_vals))
    x_ga = np.arange(len(pms))

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    ax.errorbar(x_ga, gm_p, yerr=gs_p, color="#1d4ed8", lw=2.3, marker="o", ms=7.5, capsize=5,
                label="GA Mean $\\pm$ 1 Std (20 seeds)")
    ax.plot(x_ga, gb_p, color="#0284c7", ls="--", lw=1.8, marker="^", ms=6.5, label="GA Best of 20 Seeds")
    ax.axhline(aco_def_mean, color="#dc2626", ls=":", lw=1.8, label=f"Default ACO ($\\rho={C['rho']}$) Mean = RM {aco_def_mean:.2f}{usym}")
    ax.axhline(man_tr, color="#15803d", ls="-.", lw=1.4, label=f"{man_lbl} = RM {man_tr:.2f}{usym}")
    ax.scatter([x_ga[best_ga_idx]], [gm_p[best_ga_idx]], color="#facc15", edgecolor="#0f172a", s=160, zorder=6,
               label=f"Optimal $p_{{\\mathrm{{mut}}}}={pms[best_ga_idx]:.3f}$ (Mean RM {gm_p[best_ga_idx]:.2f}{usym})")

    pad_y = 0.5 if is_gso else 2.5
    for xi, mv, sv in zip(x_ga, gm_p, gs_p):
        ax.text(xi, mv + sv + pad_y, f"{mv:.2f}{usym}" if is_gso else f"{mv:.1f}k",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax.set_xticks(x_ga)
    ax.set_xticklabels([f"{pm:.3f}\n(~{pm*nb:.1f} flips)" for pm in pms])
    ax.set_xlabel(f"GA Per-Bit Mutation Rate $p_{{\\mathrm{{mut}}}}$ (Expected Flips per {nb}-Bit Child)")
    ax.set_ylabel(f"Final Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit})")
    ax.set_ylim(min(np.min(gb_p), aco_def_mean) - (1.5 if is_gso else 10), np.max(gm_p + gs_p) + (4.2 if is_gso else 28))
    ax.set_title(
        f"Parameter Study A: GA Mutation Rate $p_{{\\mathrm{{mut}}}}$ Sensitivity [{mode.upper()}] (20 Seeds, {budget:,} Evals)\n"
        "Classic U-Curve: Low Mutation Stalls Truncation GA; High Mutation Disrupts Feasible Solutions",
        fontsize=10.8,
    )
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left" if is_gso else "upper right", framealpha=0.95, fontsize=8.4)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.88, bottom=0.19)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}stage3_plot3_param_study_ga.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # STAGE 3 PLOT 4: Parameter Study B — ACO Evaporation Rate rho
    # ------------------------------------------------------------------
    rhos = [float(r["rho"]) for r in param_aco]
    am_p = np.array([float(r["mean_rm"]) / div for r in param_aco])
    as_p = np.array([float(r["std_rm"]) / div for r in param_aco])
    ab_p = np.array([float(r["best_rm"]) / div for r in param_aco])
    best_aco_idx = int(np.argmin(am_p))
    ga_def_mean = float(np.mean(g_vals))
    x_ac = np.arange(len(rhos))

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    ax.errorbar(x_ac, am_p, yerr=as_p, color="#dc2626", lw=2.3, marker="s", ms=7.5, capsize=5,
                label="ACO Mean $\\pm$ 1 Std (20 seeds)")
    ax.plot(x_ac, ab_p, color="#ea580c", ls="--", lw=1.8, marker="^", ms=6.5, label="ACO Best of 20 Seeds")
    ax.axhline(ga_def_mean, color="#1d4ed8", ls=":", lw=1.8, label=f"Default GA ($p_{{\\mathrm{{mut}}}}={C['p_mut']}$) Mean = RM {ga_def_mean:.2f}{usym}")
    ax.axhline(man_tr, color="#15803d", ls="-.", lw=1.4, label=f"{man_lbl} = RM {man_tr:.2f}{usym}")
    ax.scatter([x_ac[best_aco_idx]], [am_p[best_aco_idx]], color="#facc15", edgecolor="#0f172a", s=160, zorder=6,
               label=f"Optimal $\\rho={rhos[best_aco_idx]:.2f}$ (Mean RM {am_p[best_aco_idx]:.2f}{usym})")

    for xi, mv, sv in zip(x_ac, am_p, as_p):
        ax.text(xi, mv + sv + (0.45 if is_gso else 2.2), f"{mv:.2f}{usym}" if is_gso else f"{mv:.1f}k",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax.set_xticks(x_ac); ax.set_xticklabels([f"{rh:.2f}" for rh in rhos])
    ax.set_xlabel("ACO Pheromone Evaporation Rate $\\rho$")
    ax.set_ylabel(f"Final Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit})")
    ax.set_ylim(min(np.min(ab_p), ga_def_mean) - (1.5 if is_gso else 10), np.max(am_p + as_p) + (3.6 if is_gso else 26))
    ax.set_title(
        f"Parameter Study B: ACO Evaporation Rate $\\rho$ Sensitivity [{mode.upper()}] (20 Seeds, {budget:,} Evals)\n"
        f"Optimal $\\rho = {rhos[best_aco_idx]:.2f}$ Achieves Lowest Mean Cost (RM {am_p[best_aco_idx]:.2f}{usym}/day)",
        fontsize=10.8,
    )
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8.4)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.88, bottom=0.18)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}stage3_plot4_param_study_aco.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # STAGE 3 PLOT 5: Overall Best-of-20 Decoded Table & Heaviside Equation
    # ------------------------------------------------------------------
    ga_b, ac_b = best20["GA"], best20["ACO"]
    fig = plt.figure(figsize=(14.6, 11.6) if is_gso else (13.4, 7.8))
    fig.suptitle(
        f"Stage 3 Overall Best-of-20 Decoded {nb}-Bit Chromosomes & Scheduling Equation [{mode.upper()}]",
        fontsize=12.8, fontweight="bold", y=0.978 if is_gso else 0.968,
    )
    if is_gso:
        s1 = f"Best GA (seed={ga_b['best_seed']}): Train RM {float(ga_b['train_rm_day'])/1e6:.2f}M/d | Peak RM {float(ga_b['peak_total_rm'])/1e6:.2f}M | 31-Day Avg RM {float(ga_b['month31_mean_total_rm'])/1e6:.2f}M/d ({ga_b['month31_zero_blackout_days']}/31 Zero Blackout)"
        s2 = f"Best ACO (seed={ac_b['best_seed']}): Train RM {float(ac_b['train_rm_day'])/1e6:.2f}M/d | Peak RM {float(ac_b['peak_total_rm'])/1e6:.2f}M | 31-Day Avg RM {float(ac_b['month31_mean_total_rm'])/1e6:.2f}M/d ({ac_b['month31_zero_blackout_days']}/31 Zero Blackout)"
        s3 = r"Equation: $S(\mathbf{b},t)=\sum_{i=1}^{33}\, u\!\left(D_{\mathrm{net}}(t)-(12{,}600+600\,q_i)\right)\!\left[P_{\min,i}+\alpha(t)(P_{\max,i}-P_{\min,i})\right]$,   $q_i=8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}$"
    else:
        s1 = f"Best GA (seed={ga_b['best_seed']}): RM {float(ga_b['peak_total_rm']):,.2f}/day | Waste = {float(ga_b['peak_waste_mwh']):,.0f} MWh | Uptime = {ga_b['peak_uptime_h']} unit-h"
        s2 = f"Best ACO (seed={ac_b['best_seed']}): RM {float(ac_b['peak_total_rm']):,.2f}/day | Waste = {float(ac_b['peak_waste_mwh']):,.0f} MWh | Uptime = {ac_b['peak_uptime_h']} unit-h"
        s3 = r"Equation: $S(\mathbf{b},t)=\sum_{i=1}^{10}\, u\!\left(D(t)-100\,q_i\right)\!\left[P_{\min,i}+\alpha(t)(P_{\max,i}-P_{\min,i})\right]$,   $q_i=8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}$"

    ax_box = fig.add_axes([0.06, 0.855 if is_gso else 0.755, 0.88, 0.095 if is_gso else 0.16])
    ax_box.set_facecolor("#f8fafc")
    for sp in ax_box.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(1.0)
    ax_box.set_xticks([]); ax_box.set_yticks([])
    ax_box.text(0.5, 0.52, f"{s1}\n{s2}\n{s3}", ha="center", va="center", fontsize=8.8 if is_gso else 9.0, linespacing=1.65, transform=ax_box.transAxes)

    ax = fig.add_axes([0.03, 0.062 if is_gso else 0.115, 0.94, 0.765 if is_gso else 0.61])
    ax.axis("off")

    col_labels = [
        "ID", "Station / Generator", "Class", "$P_{\\max}$\n(MW)",
        "GA\n4-bit", "GA\n$q_i$", "GA $D_{\\mathrm{cut}}$\n(MW)", "GA\nUp",
        "ACO\n4-bit", "ACO\n$q_i$", "ACO $D_{\\mathrm{cut}}$\n(MW)", "ACO\nUp",
    ]
    cls_bg = {
        "Coal-USC": "#f1f5f9", "Coal-Sub": "#e2e8f0", "Coal-Base": "#e2e8f0", "Hydro": "#e0f2fe",
        "CCGT-New": "#ecfdf5", "CCGT-Mid": "#fefce8", "CCGT-Old": "#fff7ed",
        "GT-Shldr": "#fff7ed", "Gas-Conv": "#fee2e2", "Gas-OCGT": "#fecaca", "OCGT-Peak": "#fecaca",
    }
    rows_tbl, cell_colors = [], []
    for i in range(n):
        gq, aq = int(ga_b[f"q{i+1}"]), int(ac_b[f"q{i+1}"])
        gdc = "OFF" if (is_gso and gq == 15) else f"{float(ga_b[f'dcut{i+1}']):,.0f}"
        adc = "OFF" if (is_gso and aq == 15) else f"{float(ac_b[f'dcut{i+1}']):,.0f}"
        rows_tbl.append([
            f"G{i+1:02d}", C["gen_short"][i][:28], C["gen_class"][i], f"{C['p_max'][i]:,.0f}",
            ga_b[f"bin{i+1}"], str(gq), gdc, f"{ga_b[f'up{i+1}']}h",
            ac_b[f"bin{i+1}"], str(aq), adc, f"{ac_b[f'up{i+1}']}h",
        ])
        cell_colors.append([cls_bg.get(C["gen_class"][i], "#ffffff")] * len(col_labels))

    col_widths = [0.045, 0.225, 0.085, 0.06, 0.06, 0.045, 0.09, 0.045, 0.06, 0.045, 0.09, 0.045]
    tbl = ax.table(cellText=rows_tbl, colLabels=col_labels, cellColours=cell_colors,
                   colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.9 if is_gso else 8.9)
    tbl.scale(1.0, 1.13 if is_gso else 1.52)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.0 if is_gso else 8.8)
            cell.set_height(cell.get_height() * 1.6)
        elif c == 1:
            cell.set_text_props(ha="left")
        elif c in (4, 8):
            cell.set_text_props(fontfamily="monospace", fontweight="bold")

    add_footer(fig, C, y=0.010, fontsize=7.6)
    p = os.path.join(BASE_DIR, f"{pref}stage3_plot5_best20_equations.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    for s in saved:
        print(f"Saved -> {s}")
    if os.environ.get("HEADLESS", "0") != "1":
        plt.show()


if __name__ == "__main__":
    main()
