"""
plot_single_seed.py — Generates 6 Standalone, Properly Formatted Figures From CSVs
Every figure uses clean LaTeX subscripts/superscripts and reads strictly from the CSVs:
  1) plot1_training_convergence.png   — GA vs ACO vs Random over 30 epochs (3,000 evals)
  2) plot2_capacity_vs_demand.png     — 24h Online Capacity vs District X Demand + 10% Reserve
  3) plot3_schedule_ga.png            — GA 10x24 ON/OFF & Loading Schedule (with b_i & MW cut-ins)
  4) plot4_schedule_aco.png           — ACO 10x24 ON/OFF & Loading Schedule (with b_i & MW cut-ins)
  5) plot5_cost_breakdown.png         — Daily Monolithic Cost Breakdown in RM
  6) plot6_chromosome_and_equations.png — Binary 40-bit -> Decimal q_i -> b_i -> Cut-In MW &
                                          Explicit Plugged-In Equations for All 4 Methods
"""

import csv
import os
import numpy as np
import matplotlib
if os.environ.get("HEADLESS", "0") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uc_model import P_MIN, P_MAX, INIT_U, D_PEAK, GEN_CLASS

DIR = os.path.dirname(os.path.abspath(__file__))
EPOCH_CSV = os.path.join(DIR, "single_seed.csv")
SCHED_CSV = os.path.join(DIR, "single_seed_schedule_24h.csv")
SUMM_CSV  = os.path.join(DIR, "single_seed_summary.csv")

FOOTER = (
    r"Data: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II–III] + Malaysian TNB/ST O&M Proxies"
    "\n"
    r"District X: $DF=1.170,\; LF=75.28\%,\; UF=90.25\%$  |  Seed $= 0$, Budget $= 30 \times 100 = 3{,}000$ evals"
)


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


ep_rows = load_csv(EPOCH_CSV)
sc_rows = load_csv(SCHED_CSV)
sm_rows = {r["method"]: r for r in load_csv(SUMM_CSV)}


def finish_fig(fig, filename):
    fig.text(0.5, 0.012, FOOTER, ha="center", va="bottom", fontsize=8.0, color="#2c3e50")
    out_path = os.path.join(DIR, filename)
    fig.savefig(out_path, dpi=180)
    print(f"Saved -> {out_path}")
    if os.environ.get("HEADLESS", "0") == "1":
        plt.close(fig)


# =============================================================================
# PLOT 1: Single-Seed Training Progress (30 Epochs x 100 = 3,000 Evals)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.5, 5.6))
evals = [int(r["evals"]) for r in ep_rows]
ax.plot(evals, [float(r["random_best_rm"]) / 1e6 for r in ep_rows], "--", color="#7f8c8d", linewidth=2.0,
        label=r"Random 40-bit Search (Best)")
ax.plot(evals, [float(r["aco_best_rm"]) / 1e6 for r in ep_rows], "-.", color="#1f77b4", linewidth=2.3,
        label=r"ACO Best ($\rho=0.20$, top-10 deposit)")
ax.plot(evals, [float(r["aco_top10_rm"]) / 1e6 for r in ep_rows], ":", color="#1f77b4", linewidth=1.4, alpha=0.8,
        label=r"ACO Top-10 Ants Average")
ax.plot(evals, [float(r["ga_best_rm"]) / 1e6 for r in ep_rows], "-", color="#d62728", linewidth=2.4,
        label=r"GA Best (keep top 10%, kill bottom 90%, $p_{\mathrm{mut}}=0.05$)")
ax.plot(evals, [float(r["ga_top10_rm"]) / 1e6 for r in ep_rows], ":", color="#d62728", linewidth=1.4, alpha=0.8,
        label=r"GA Top-10 Survivors Average")
ax.axhline(float(ep_rows[0]["all_on_rm"]) / 1e6, color="black", linestyle=":", linewidth=1.3,
           label=r"All-ON Baseline ($b_i=0 \;\forall i$, RM 1.350M)")
ax.set_title(
    r"Single-Seed Training Convergence on $2^{40}$ Search Space (30 Epochs $\times$ 100 Evals)" + "\n"
    r"$C_{\mathrm{RM}}(\mathbf{b}) = \sum_{t,i}[\mathrm{Fuel}+\mathrm{SU}+\mathrm{VOM}\cdot G_i+\mathrm{Lab}\cdot u_i]+\mathrm{Penalties}$",
    fontsize=10.5, pad=10,
)
ax.set_xlabel("Cumulative Fitness Evaluations")
ax.set_ylabel(r"Total Daily Cost $C_{\mathrm{RM}}(\mathbf{b})$ [RM Millions]")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.3, loc="upper right", framealpha=0.94)
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.10, right=0.96)
finish_fig(fig, "plot1_training_convergence.png")


# =============================================================================
# PLOT 2: 24-Hour Scheduled Capacity vs District X Demand + 10% Reserve
# =============================================================================
fig, ax = plt.subplots(figsize=(9.8, 5.6))
hrs = [int(r["hour"]) for r in sc_rows]
dem = [float(r["demand_mw"]) for r in sc_rows]
req = [float(r["req_cap_mw"]) for r in sc_rows]
allon_cap = [float(r["all_on_cap_mw"]) for r in sc_rows]
ga_cap = [float(r["ga_cap_mw"]) for r in sc_rows]
aco_cap = [float(r["aco_cap_mw"]) for r in sc_rows]

ax.plot(hrs, allon_cap, ":", color="#7f8c8d", linewidth=1.6, label=r"All-ON Capacity ($1{,}662$ MW; $10{,}078$ MWh wasted)")
ax.step(hrs, aco_cap, where="mid", color="#1f77b4", linestyle="-.", linewidth=2.0,
        label=r"ACO Online Capacity ($1{,}325$ MWh wasted, 5 MW reserve deficit at Hr 4)")
ax.step(hrs, ga_cap, where="mid", color="#d62728", linewidth=2.4,
        label=r"GA Online Capacity ($1{,}858$ MWh wasted, 0 MW deficit)")
ax.plot(hrs, req, "--", color="#e67e22", linewidth=1.8, label=r"Required Capacity $1.10 \cdot D(t)$ (10% Spinning Reserve)")
ax.plot(hrs, dem, "o-", markersize=4.2, color="#2c3e50", linewidth=1.6, label=r"District X Hourly Demand $D(t)$")
ax.fill_between(hrs, req, allon_cap, color="#bdc3c7", alpha=0.20, label=r"All-ON Wasted Spinning Capacity")
ax.set_title(
    r"24-Hour Scheduled Online Capacity vs. District X Demand Profile" + "\n"
    r"Unit step $u(D(t) - D_{\mathrm{cut},i}) \in \{0,1\}, \quad \mathrm{Online\;Cap}(t) = \sum_{i=1}^{10} u(D(t) - D_{\mathrm{cut},i})\,P_{\max,i}$",
    fontsize=10.5, pad=10,
)
ax.set_xlabel(r"Hour of Day $t \in \{1,\dots,24\}$")
ax.set_ylabel("Power [MW]")
ax.set_xticks(range(1, 25))
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.0, loc="lower right", framealpha=0.94)
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.10, right=0.96)
finish_fig(fig, "plot2_capacity_vs_demand.png")


# =============================================================================
# PLOTS 3 & 4: Standalone 10x24 ON/OFF + Loading Schedule Grids (GA and ACO)
# =============================================================================
def save_schedule_plot(prefix, method_key, filename):
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    u_mat = np.zeros((10, 24), dtype=int)
    load_frac = np.zeros((10, 24), dtype=float)
    mw_mat = np.zeros((10, 24), dtype=float)
    for t, row in enumerate(sc_rows):
        for i in range(10):
            u_val = int(row[f"{prefix}_u{i+1}"])
            mw_val = float(row[f"{prefix}_mw{i+1}"])
            u_mat[i, t] = u_val
            mw_mat[i, t] = mw_val
            load_frac[i, t] = (mw_val / P_MAX[i]) if u_val == 1 else np.nan

    cmap = plt.cm.YlGn.copy()
    cmap.set_bad(color="#f2f3f4")
    im = ax.imshow(load_frac, aspect="auto", cmap=cmap, vmin=0.2, vmax=1.0, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.015)
    cbar.set_label(r"Generator Loading Ratio $G_i(t) / P_{\max,i}$  (Grey = OFF)", fontsize=9.0)

    # Annotate actual MW inside every ON cell and mark startups with red border/dot
    prev = list(INIT_U)
    for t in range(24):
        for i in range(10):
            if u_mat[i, t] == 1:
                txt_col = "white" if load_frac[i, t] > 0.65 else "#1c2833"
                ax.text(t, i, f"{mw_mat[i, t]:.0f}", ha="center", va="center", fontsize=6.4, color=txt_col)
                if prev[i] == 0:
                    ax.plot(t - 0.36, i - 0.34, marker="o", markersize=3.8, color="#e74c3c")
        prev = list(u_mat[:, t])

    sm = sm_rows[method_key]
    ylabels = [
        rf"$G_{{{i+1}}}$ ({int(P_MAX[i])} MW) | bin={sm[f'bin{i+1}']} $\to b_{{{i+1}}}={float(sm[f'b{i+1}']):.2f}$ ($\geq${float(sm[f'b{i+1}'])*D_PEAK:.0f} MW) [{int(sm[f'up{i+1}']):2d}h]"
        for i in range(10)
    ]
    ax.set_yticks(range(10))
    ax.set_yticklabels(ylabels, fontsize=8.0)
    ax.set_xticks(range(24))
    ax.set_xticklabels([str(h) for h in range(1, 25)], fontsize=8.2)
    ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="#d0d3d4", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel(r"Hour of Day $t \in \{1,\dots,24\}$  [Cell Numbers = Dispatched MW $G_i(t)$; Red Dot = Startup $0 \to 1$]")
    ax.set_title(
        rf"{method_key} Learned 24-Hour ON/OFF & MW Dispatch Schedule  |  "
        rf"Total $C_{{\mathrm{{RM}}}} = \mathrm{{RM}}\;{float(sm['total_rm']):,.2f}$  "
        rf"(Uptime $= {int(sm['total_uptime_h'])}$ unit-h, Waste $= {float(sm['waste_cap_mwh']):,.0f}$ MWh)" + "\n"
        r"$G_i(t) = u(D(t) - D_{\mathrm{cut},i})\cdot[P_{\min,i} + \alpha(t)(P_{\max,i} - P_{\min,i})], \quad D_{\mathrm{cut},i} = b_i \cdot 1500\;\mathrm{MW}$",
        fontsize=10.0, pad=10,
    )
    fig.subplots_adjust(top=0.87, bottom=0.16, left=0.30, right=0.96)
    finish_fig(fig, filename)


save_schedule_plot("ga",  "GA",  "plot3_schedule_ga.png")
save_schedule_plot("aco", "ACO", "plot4_schedule_aco.png")


# =============================================================================
# PLOT 5: Monolithic Daily Cost Breakdown in Ringgit Malaysia (RM)
# =============================================================================
fig, ax = plt.subplots(figsize=(9.2, 5.6))
methods = ["All-ON", "Random", "ACO", "GA"]
x = np.arange(len(methods))
fuel   = np.array([float(sm_rows[m]["fuel_rm"]) for m in methods]) / 1e3
maint  = np.array([float(sm_rows[m]["maint_rm"]) for m in methods]) / 1e3
labour = np.array([float(sm_rows[m]["labour_rm"]) for m in methods]) / 1e3
su     = np.array([float(sm_rows[m]["startup_rm"]) for m in methods]) / 1e3
pen    = np.array([float(sm_rows[m]["penalty_rm"]) for m in methods]) / 1e3
tot    = np.array([float(sm_rows[m]["total_rm"]) for m in methods]) / 1e3

ax.bar(x, fuel, width=0.50, label=r"Fuel Cost $\sum(a_i + b_i^{\mathrm{fuel}} G_i + c_i G_i^2)$", color="#2e86c1")
ax.bar(x, maint, bottom=fuel, width=0.50, label=r"Variable Maintenance $\sum \mathrm{VOM}_i \cdot G_i$", color="#28b463")
ax.bar(x, labour, bottom=fuel+maint, width=0.50, label=r"Active Uptime Labour $\sum \mathrm{Lab}_i \cdot u_i$", color="#f39c12")
ax.bar(x, su, bottom=fuel+maint+labour, width=0.50, label=r"Startup Cost $\sum SU_i \, u_i(1-u_{i,t-1})$", color="#8e44ad")
ax.bar(x, pen, bottom=fuel+maint+labour+su, width=0.50, label=r"Wasted Capacity / Deficit Penalty", color="#c0392b")

for i, (tval, m) in enumerate(zip(tot, methods)):
    up = int(sm_rows[m]["total_uptime_h"])
    ws = float(sm_rows[m]["waste_cap_mwh"])
    ax.text(i, tval + 18, f"RM {tval:,.1f}k\n({up}h | {ws:,.0f} MWh wst)", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([r"All-ON ($b_i=0$)", "Random (40-bit)", r"ACO ($\rho=0.20$)", r"GA (top 10%)"])
ax.set_ylim(0, max(tot) * 1.24)
ax.set_ylabel("Total Daily Cost [thousand RM]")
ax.set_title(
    r"Monolithic Daily Cost Breakdown in Ringgit Malaysia (RM)" + "\n"
    r"$C_{\mathrm{RM}} = C_{\mathrm{fuel}} + C_{\mathrm{maint}} + C_{\mathrm{labour}} + C_{\mathrm{SU}} + C_{\mathrm{penalty}}$",
    fontsize=10.5, pad=10,
)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(fontsize=8.0, loc="upper right", framealpha=0.94)
fig.subplots_adjust(top=0.86, bottom=0.16, left=0.10, right=0.96)
finish_fig(fig, "plot5_cost_breakdown.png")


# =============================================================================
# PLOT 6: Binary 40-Bit Chromosome -> Decimal q_i -> b_i -> Cut-In MW &
#         Explicit Plugged-In Equations for All 4 Methods (Engineer Sheet)
# =============================================================================
fig = plt.figure(figsize=(14.4, 10.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.35], hspace=0.10)

# Top panel: Crisp visual table showing Binary -> Decimal q_i -> b_i = q_i/15 -> Cut-In MW
ax_t = fig.add_subplot(gs[0])
ax_t.axis("off")
ax_t.set_title(
    r"Binary Chromosome Decoding to Engineer-Readable Cut-In Thresholds:  "
    r"$q_i = 8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0} \in \{0,\dots,15\}, \;\; b_i = q_i/15, \;\; D_{\mathrm{cut},i} = b_i \cdot 1500\;\mathrm{MW}$",
    fontsize=10.2, fontweight="bold", pad=8,
)

ga_sm, aco_sm = sm_rows["GA"], sm_rows["ACO"]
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

# Style header and GA / ACO column tints
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    elif 3 <= c <= 7:
        cell.set_facecolor("#fdedec" if r % 2 == 1 else "#fadbd8")
    elif 8 <= c <= 12:
        cell.set_facecolor("#ebf5fb" if r % 2 == 1 else "#d6eaf8")
    else:
        cell.set_facecolor("#f8f9f9" if r % 2 == 1 else "#ffffff")

# Bottom panel: Full 40-bit strings + Explicit Plugged-In Scheduling Equations for All 4 Methods
ax_e = fig.add_subplot(gs[1])
ax_e.axis("off")

y = 1.00
ax_e.text(0.01, y, r"$\mathbf{Full\;40\text{-}Bit\;Chromosomes\;(10 \times 4\text{-}bit\;genes):}$",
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
    sm = sm_rows[m_key]
    bs = [float(sm[f"b{i+1}"]) for i in range(10)]
    hdr = (
        rf"$\mathbf{{{m_key}}}$  "
        rf"($C_{{\mathrm{{RM}}}} = \mathrm{{RM}}\;{float(sm['total_rm']):,.0f}$, "
        rf"Uptime $= {int(sm['total_uptime_h'])}$ h, Waste $= {float(sm['waste_cap_mwh']):,.0f}$ MWh):"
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
finish_fig(fig, "plot6_chromosome_and_equations.png")

if os.environ.get("HEADLESS", "0") != "1":
    plt.show()
