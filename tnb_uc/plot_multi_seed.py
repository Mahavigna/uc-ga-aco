"""
plot_multi_seed.py — Generates 5 Standalone Rubric Plots Strictly From Stage-3 CSVs
Proper LaTeX subscripts/superscripts and EE unit-step notation throughout:
  1) stage3_plot1_convergence_20seeds.png  — Mean Best C_RM +/- 1 SD vs Evals (20 seeds)
  2) stage3_plot2_final_boxplot_20seeds.png — Final Daily RM Cost Distribution Across 20 Seeds
  3) stage3_plot3_param_study_ga.png       — GA Mutation Rate p_mut Sweep (20 seeds)
  4) stage3_plot4_param_study_aco.png      — ACO Evaporation Rate rho Sweep (20 seeds)
  5) stage3_plot5_best20_equations.png     — Overall Best 20-Seed Binary->Decimal->Cut-In MW &
                                             Direct EE Unit-Step Scheduling Equations
"""

import csv
import os
import numpy as np
import matplotlib
if os.environ.get("HEADLESS", "0") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uc_model import P_MIN, P_MAX, D_PEAK, GEN_CLASS

DIR = os.path.dirname(os.path.abspath(__file__))

FOOTER = (
    r"Data: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II–III] + Malaysian TNB/ST O&M Proxies"
    "\n"
    r"District X: $DF=1.170,\; LF=75.28\%,\; UF=90.25\%$  |  20 Seeds ($0\dots 19$), Matched Budget $= 30 \times 100 = 3{,}000$ evals"
)


def load_csv(filename):
    with open(os.path.join(DIR, filename), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finish_fig(fig, filename):
    fig.text(0.5, 0.012, FOOTER, ha="center", va="bottom", fontsize=7.9, color="#2c3e50")
    out_path = os.path.join(DIR, filename)
    fig.savefig(out_path, dpi=180)
    print(f"Saved -> {out_path}")
    if os.environ.get("HEADLESS", "0") == "1":
        plt.close(fig)


seed_rows = load_csv("stage3_per_seed.csv")
conv_rows = load_csv("stage3_convergence.csv")
ga_p_rows = load_csv("stage3_param_ga.csv")
ac_p_rows = load_csv("stage3_param_aco.csv")
best_rows = {r["method"]: r for r in load_csv("stage3_best20_summary.csv")}


# =============================================================================
# PLOT 1: 20-Seed Averaged Convergence Curves (+/- 1 SD)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.6, 5.8))
evals = np.array([int(r["evals"]) for r in conv_rows])

for lbl, m_col, s_col, col, ls in [
    ("Random 40-bit Search", "random_mean", "random_std", "#7f8c8d", "--"),
    (r"ACO ($\rho = 0.20$, top-10 deposit)", "aco_mean", "aco_std", "#1f77b4", "-."),
    (r"GA (top 10% survive, $p_{\mathrm{mut}} = 0.05$)", "ga_mean", "ga_std", "#d62728", "-"),
]:
    mu = np.array([float(r[m_col]) for r in conv_rows]) / 1e6
    sd = np.array([float(r[s_col]) for r in conv_rows]) / 1e6
    ax.plot(evals, mu, linestyle=ls, color=col, linewidth=2.3, label=lbl)
    ax.fill_between(evals, mu - sd, mu + sd, color=col, alpha=0.15)

all_on = float(conv_rows[0]["all_on_rm"]) / 1e6
manual = float(conv_rows[0]["manual_guess_rm"]) / 1e6
ax.axhline(all_on, color="black", linestyle=":", linewidth=1.3,
           label=rf"All-ON Baseline ($b_i=0$, RM {all_on:.3f}M)")
ax.axhline(manual, color="#27ae60", linestyle="--", linewidth=1.2, alpha=0.85,
           label=rf"Manual Guess 1 (RM {manual:.3f}M)")

ax.set_title(
    r"20-Seed Averaged Convergence Curves (Mean $\pm 1\;\mathrm{SD}$, Budget $= 3{,}000$ Evals)" + "\n"
    r"$C_{\mathrm{RM}}(\mathbf{b}) = \sum_{t,i}[\mathrm{Fuel}+\mathrm{SU}+\mathrm{VOM}\cdot G_i+\mathrm{Lab}\cdot u_i]+\mathrm{Penalties}$",
    fontsize=10.3, pad=10,
)
ax.set_xlabel("Cumulative Fitness Evaluations")
ax.set_ylabel(r"Best Daily Cost $C_{\mathrm{RM}}(\mathbf{b})$ [RM Millions]")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.1, loc="upper right", framealpha=0.94)
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.10, right=0.96)
finish_fig(fig, "stage3_plot1_convergence_20seeds.png")


# =============================================================================
# PLOT 2: Final Cost Distribution Across All 20 Seeds (Boxplot + Individual Runs)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.2, 5.8))
rnd_f = np.array([float(r["random_rm"]) for r in seed_rows]) / 1e3
aco_f = np.array([float(r["aco_rm"]) for r in seed_rows]) / 1e3
ga_f  = np.array([float(r["ga_rm"]) for r in seed_rows]) / 1e3

bp = ax.boxplot([rnd_f, aco_f, ga_f], positions=[1, 2, 3], widths=0.45, patch_artist=True,
                medianprops=dict(color="black", linewidth=1.8))
colors = ["#d5d8dc", "#aed6f1", "#f5b7b1"]
edge_c = ["#566573", "#1f77b4", "#c0392b"]
for patch, fc, ec in zip(bp["boxes"], colors, edge_c):
    patch.set_facecolor(fc)
    patch.set_edgecolor(ec)
    patch.set_linewidth(1.4)

jit = np.random.default_rng(42)
for pos, arr, ec in [(1, rnd_f, "#566573"), (2, aco_f, "#1f77b4"), (3, ga_f, "#c0392b")]:
    xs = pos + jit.uniform(-0.12, 0.12, size=len(arr))
    ax.scatter(xs, arr, color=ec, s=26, alpha=0.80, zorder=4)
    ax.text(pos, arr.max() + 3.0,
            f"Best: {arr.min():,.1f}k\nMean: {arr.mean():,.1f}k\nSD: {arr.std(ddof=1):,.1f}k",
            ha="center", va="bottom", fontsize=8.0, color=ec, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))

ga_wins = sum(1 for r in seed_rows if r["winner_ga_vs_aco"] == "GA")
ax.axhline(float(seed_rows[0]["manual_guess_rm"]) / 1e3, color="#27ae60", linestyle="--", linewidth=1.2,
           label=rf"Manual Guess 1 (RM {float(seed_rows[0]['manual_guess_rm'])/1e3:,.1f}k)")
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["Random (40-bit)", r"ACO ($\rho = 0.20$)", r"GA ($p_{\mathrm{mut}} = 0.05$)"])
ax.set_ylim(min(ga_f.min(), aco_f.min()) - 8, rnd_f.max() + 26)
ax.set_ylabel(r"Final Best Daily Cost $C_{\mathrm{RM}}$ [thousand RM]")
ax.set_title(
    f"Final Daily Cost Across 20 Independent Seeds (GA Wins {ga_wins}/20 Head-to-Head vs. ACO)\n"
    r"Identical 40-Bit Encoding ($2^{40}$ States) & Matched Budget ($3{,}000$ Evaluations)",
    fontsize=10.3, pad=10,
)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(fontsize=8.3, loc="upper right")
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.11, right=0.96)
finish_fig(fig, "stage3_plot2_final_boxplot_20seeds.png")


# =============================================================================
# PLOT 3: GA Parameter Study (Mutation Rate p_mut, 20 Seeds)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.2, 5.6))
x_lbl = [f"{float(r['p_mut']):.3g}" for r in ga_p_rows]
xp = np.arange(len(x_lbl))
mu = np.array([float(r["mean_rm"]) for r in ga_p_rows]) / 1e3
sd = np.array([float(r["std_rm"]) for r in ga_p_rows]) / 1e3
bs = np.array([float(r["best_rm"]) for r in ga_p_rows]) / 1e3

ax.errorbar(xp, mu, yerr=sd, marker="o", markersize=7, capsize=5, linewidth=2.2,
            color="#c0392b", label=r"Mean $\pm 1\;\mathrm{SD}$ (20 seeds)")
ax.plot(xp, bs, marker="D", markersize=6, linestyle="--", linewidth=1.6,
        color="#2c3e50", label="Best of 20 Seeds")
for i, (m_v, s_v) in enumerate(zip(mu, sd)):
    ax.text(i, m_v + s_v + 1.5, f"{m_v:,.1f}k\n(±{s_v:.1f}k)", ha="center", va="bottom",
            fontsize=7.9, color="#922b21")

ax.set_xticks(xp)
ax.set_xticklabels(x_lbl)
ax.set_ylim(bs.min() - 6, (mu + sd).max() + 14)
ax.set_xlabel(r"GA Bit-Flip Mutation Rate $p_{\mathrm{mut}}$  (per bit across 40-bit chromosome)")
ax.set_ylabel(r"Final Best Daily Cost $C_{\mathrm{RM}}$ [thousand RM]")
ax.set_title(
    r"GA Parameter Study: Effect of Mutation Rate $p_{\mathrm{mut}}$ (20 Seeds, Budget $= 3{,}000$ Evals)" + "\n"
    r"Fixed: $\mathrm{POP}=100$, Epochs $=30$, Truncation Top $10\%$, Single-Point Crossover $p_c=0.85$",
    fontsize=10.2, pad=10,
)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="upper right")
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.11, right=0.96)
finish_fig(fig, "stage3_plot3_param_study_ga.png")


# =============================================================================
# PLOT 4: ACO Parameter Study (Evaporation Rate rho, 20 Seeds)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.2, 5.6))
x_lbl2 = [f"{float(r['rho']):.2f}" for r in ac_p_rows]
xp2 = np.arange(len(x_lbl2))
mu2 = np.array([float(r["mean_rm"]) for r in ac_p_rows]) / 1e3
sd2 = np.array([float(r["std_rm"]) for r in ac_p_rows]) / 1e3
bs2 = np.array([float(r["best_rm"]) for r in ac_p_rows]) / 1e3

ax.errorbar(xp2, mu2, yerr=sd2, marker="s", markersize=7, capsize=5, linewidth=2.2,
            color="#1f77b4", label=r"Mean $\pm 1\;\mathrm{SD}$ (20 seeds)")
ax.plot(xp2, bs2, marker="D", markersize=6, linestyle="--", linewidth=1.6,
        color="#2c3e50", label="Best of 20 Seeds")
for i, (m_v, s_v) in enumerate(zip(mu2, sd2)):
    ax.text(i, m_v + s_v + 1.5, f"{m_v:,.1f}k\n(±{s_v:.1f}k)", ha="center", va="bottom",
            fontsize=7.9, color="#154360")

ax.set_xticks(xp2)
ax.set_xticklabels(x_lbl2)
ax.set_ylim(bs2.min() - 6, (mu2 + sd2).max() + 14)
ax.set_xlabel(r"ACO Pheromone Evaporation Rate $\rho$")
ax.set_ylabel(r"Final Best Daily Cost $C_{\mathrm{RM}}$ [thousand RM]")
ax.set_title(
    r"ACO Parameter Study: Effect of Evaporation Rate $\rho$ (20 Seeds, Budget $= 3{,}000$ Evals)" + "\n"
    r"Fixed: Ants $=100$, Epochs $=30$, Top-10 Deposit $Q/(C_{\mathrm{RM}}+1)$ with $Q = 10^6$",
    fontsize=10.2, pad=10,
)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="upper right")
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.11, right=0.96)
finish_fig(fig, "stage3_plot4_param_study_aco.png")


# =============================================================================
# PLOT 5: Overall Best 20-Seed Chromosomes & Direct EE Unit-Step Equations
# =============================================================================
fig = plt.figure(figsize=(14.4, 10.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.35], hspace=0.10)

ax_t = fig.add_subplot(gs[0])
ax_t.axis("off")
ax_t.set_title(
    r"Overall Best 20-Seed Binary Chromosomes Decoded to Engineer Cut-In Thresholds:  "
    r"$q_i = 8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0} \in \{0,\dots,15\}, \;\; b_i = q_i/15, \;\; D_{\mathrm{cut},i} = 100\,q_i\;\mathrm{MW}$",
    fontsize=10.0, fontweight="bold", pad=8,
)

ga_sm, aco_sm = best_rows["GA"], best_rows["ACO"]
col_labels = [
    "Unit", "Class", r"$P_{\max}$" + "\n(MW)",
    "GA\n4-Bit", r"GA $q_i$", r"GA $b_i$", "GA Cut-In\n(MW)", "GA\nUp",
    "ACO\n4-Bit", r"ACO $q_i$", r"ACO $b_i$", "ACO Cut-In\n(MW)", "ACO\nUp",
]
table_data = []
for i in range(10):
    gb, ab = float(ga_sm[f"b{i+1}"]), float(aco_sm[f"b{i+1}"])
    table_data.append([
        f"G{i+1}", GEN_CLASS[i], f"{P_MAX[i]:.0f}",
        ga_sm[f"bin{i+1}"], ga_sm[f"q{i+1}"], f"{gb:.3f}", f"{gb*D_PEAK:.0f} MW", f"{ga_sm[f'up{i+1}']} h",
        aco_sm[f"bin{i+1}"], aco_sm[f"q{i+1}"], f"{ab:.3f}", f"{ab*D_PEAK:.0f} MW", f"{aco_sm[f'up{i+1}']} h",
    ])

tbl = ax_t.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.4)
tbl.scale(1.0, 1.38)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_height(cell.get_height() * 1.45)
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    elif 3 <= c <= 7:
        cell.set_facecolor("#fdedec" if r % 2 == 1 else "#fadbd8")
    elif 8 <= c <= 12:
        cell.set_facecolor("#ebf5fb" if r % 2 == 1 else "#d6eaf8")
    else:
        cell.set_facecolor("#f8f9f9" if r % 2 == 1 else "#ffffff")

ax_e = fig.add_subplot(gs[1])
ax_e.axis("off")

y = 1.00
ax_e.text(0.01, y, r"$\mathbf{Overall\;Best\;40\text{-}Bit\;Chromosomes\;Across\;All\;20\;Seeds\;(10 \times 4\text{-}bit\;genes):}$",
          fontsize=9.4, va="top", ha="left")
y -= 0.065
ax_e.text(0.02, y, f"GA  (RM {float(ga_sm['total_rm']):,.2f}):  {ga_sm['bits_40']}",
          family="monospace", fontsize=8.8, color="#922b21", va="top", ha="left")
y -= 0.060
ax_e.text(0.02, y, f"ACO (RM {float(aco_sm['total_rm']):,.2f}):  {aco_sm['bits_40']}",
          family="monospace", fontsize=8.8, color="#154360", va="top", ha="left")

y -= 0.085
ax_e.text(0.01, y,
          r"$\mathbf{Direct\;Plugged\text{-}In\;Scheduling\;Equations\;Using\;EE\;Unit\;Step\;Function}\;\;"
          r"u(x)=\{1\;\mathrm{if}\;x\geq 0,\;0\;\mathrm{if}\;x<0\}:$",
          fontsize=9.3, va="top", ha="left")

y -= 0.065
for m_key, m_col in [("All-ON", "#34495e"), ("Random", "#5d6d7e"), ("ACO", "#154360"), ("GA", "#922b21")]:
    sm = best_rows[m_key]
    bs = [float(sm[f"b{i+1}"]) for i in range(10)]
    hdr = (
        rf"$\mathbf{{{m_key}}}$  "
        rf"($C_{{\mathrm{{RM}}}} = \mathrm{{RM}}\;{float(sm['total_rm']):,.0f}$, "
        rf"Uptime $= {int(sm['total_uptime_h'])}$ h, Waste $= {float(sm['waste_cap_mwh']):,.0f}$ MWh, "
        rf"Deficit $= {float(sm['deficit_mw']):.0f}$ MW):"
    )
    eq_line1 = " + ".join(
        rf"u(D-{bs[i]*D_PEAK:.0f})[{P_MIN[i]:.0f}+{P_MAX[i]-P_MIN[i]:.0f}\alpha]"
        for i in range(5)
    )
    eq_line2 = " + ".join(
        rf"u(D-{bs[i]*D_PEAK:.0f})[{P_MIN[i]:.0f}+{P_MAX[i]-P_MIN[i]:.0f}\alpha]"
        for i in range(5, 10)
    )
    ax_e.text(0.02, y, hdr, fontsize=8.7, color=m_col, va="top", ha="left")
    ax_e.text(0.04, y - 0.046, rf"$S(t) = {eq_line1}$", fontsize=8.3, color="#1c2833", va="top", ha="left")
    ax_e.text(0.088, y - 0.092, rf"$+\; {eq_line2}\;\;[\mathrm{{MW}}]$", fontsize=8.3, color="#1c2833", va="top", ha="left")
    y -= 0.170

fig.subplots_adjust(top=0.94, bottom=0.09, left=0.03, right=0.97)
finish_fig(fig, "stage3_plot5_best20_equations.png")

if os.environ.get("HEADLESS", "0") != "1":
    plt.show()
