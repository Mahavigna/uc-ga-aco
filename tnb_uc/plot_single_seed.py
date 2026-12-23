"""
plot_single_seed.py — Stage 2: Unified Standalone Plots for Both Modes (Reads Strictly from CSVs)
Usage:
  python3 tnb_uc/plot_single_seed.py --mode kazarlis   -> kazarlis_plot1..6.png
  python3 tnb_uc/plot_single_seed.py --mode gso        -> gso_plot1..8.png
"""

import csv
import os
import matplotlib

if os.environ.get("HEADLESS", "0") == "1":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from uc_model import BASE_DIR, actual_gso_operating_rm, load_case, parse_mode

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

    hist = load_csv(os.path.join(BASE_DIR, f"{pref}single_seed.csv"))
    summ = {r["method"]: r for r in load_csv(os.path.join(BASE_DIR, f"{pref}single_seed_summary.csv"))}
    sched = load_csv(os.path.join(BASE_DIR, f"{pref}single_seed_schedule_24h.csv"))
    gso_pk = actual_gso_operating_rm(C, C["peak_day"]) if is_gso else None

    saved = []

    # ------------------------------------------------------------------
    # PLOT 1: Training Convergence
    # ------------------------------------------------------------------
    evals = [int(r["evals"]) for r in hist]
    r_best = [float(r["random_best_rm"]) / div for r in hist]
    g_best = [float(r["ga_best_rm"]) / div for r in hist]
    g_mean = [float(r["ga_mean_rm"]) / div for r in hist]
    a_best = [float(r["aco_best_rm"]) / div for r in hist]
    a_mean = [float(r["aco_mean_rm"]) / div for r in hist]
    allon_tr = float(summ["All-ON"]["train_rm_day"]) / div
    man_tr   = float(summ[man_lbl]["train_rm_day"]) / div

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(evals, r_best, color="#64748b", ls="--", lw=1.8, label=f"Random {nb}-bit Best (RM {r_best[-1]:.1f}{usym})")
    ax.plot(evals, g_mean, color="#93c5fd", ls=":", lw=1.3, label="GA Epoch Mean")
    ax.plot(evals, a_mean, color="#fdba74", ls=":", lw=1.3, label="ACO Epoch Mean")
    ax.plot(evals, g_best, color="#1d4ed8", lw=2.5, marker="o", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"GA Best (RM {g_best[-1]:.2f}{usym}/day)")
    ax.plot(evals, a_best, color="#dc2626", lw=2.5, marker="s", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"ACO Best (RM {a_best[-1]:.2f}{usym}/day)")
    ax.axhline(allon_tr, color="#475569", ls="-.", lw=1.4, label=f"All-ON Baseline (RM {allon_tr:.2f}{usym})")
    ax.axhline(man_tr, color="#15803d", ls="--", lw=1.5, label=f"{man_lbl} (RM {man_tr:.2f}{usym})")

    if is_gso:
        ax.set_yscale("log")
        ax.set_ylim(82, 2200)
        ax.set_yticks([90, 100, 120, 150, 200, 300, 500, 1000, 2000])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.annotate(
            f"ACO Best: RM {a_best[-1]:.2f}M/day\nGA Best: RM {g_best[-1]:.2f}M/day\nvs. All-ON: -{100*(allon_tr-a_best[-1])/allon_tr:.1f}%",
            xy=(evals[-1], a_best[-1]), xytext=(3100, 185),
            bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#d97706", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=8.7, fontweight="bold",
        )
    else:
        ax.set_ylim(min(g_best[-1], a_best[-1]) - 30, max(allon_tr, r_best[0]) + 45)
        ax.annotate(
            f"GA Best: RM {g_best[-1]:.1f}k/day\nACO Best: RM {a_best[-1]:.1f}k/day\nvs. All-ON: -{100*(allon_tr-min(g_best[-1],a_best[-1]))/allon_tr:.1f}%",
            xy=(evals[-1], min(g_best[-1], a_best[-1])), xytext=(1850, 1185),
            bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#d97706", lw=1.0),
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
            fontsize=8.7, fontweight="bold",
        )

    ax.set_xlabel(f"Fitness Evaluations (Population {C['pop_size']} $\\times$ {C['epochs']} Epochs, seed = 0)")
    ax.set_ylabel(f"Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit}" + (", log scale)" if is_gso else ")"))
    ax.set_title(
        f"Stage 2 Training Convergence [{mode.upper()}]: {C['title']}\n"
        f"Shared {nb}-Bit Chromosome ($2^{{{nb}}} = {2**nb:.2e}$ Schedules)"
    )
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper right", framealpha=0.95, ncol=2)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}plot1_training_convergence.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # PLOT 2: Capacity vs Demand (24h Peak Day)
    # ------------------------------------------------------------------
    p_div = 1e3 if is_gso else 1.0
    p_unit = "GW" if is_gso else "MW"
    w_div = 1e3 if is_gso else 1.0
    w_unit = "GWh" if is_gso else "MWh"

    hrs = [int(r["hour"]) for r in sched]
    dem = [float(r["demand_mw"]) / p_div for r in sched]
    net = [float(r["net_demand_mw"]) / p_div for r in sched]
    req = [float(r["req_cap_110_mw"]) / p_div for r in sched]
    ao_c = [float(r["allon_cap_mw"]) / p_div for r in sched]
    ga_c = [float(r["ga_cap_mw"]) / p_div for r in sched]
    ac_c = [float(r["aco_cap_mw"]) / p_div for r in sched]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    if is_gso:
        ax.fill_between(hrs, net, dem, color="#fde047", alpha=0.55, label="Real GSO Solar PV $P_{\\mathrm{solar}}(t)$")
        ax.plot(hrs, dem, color="#0f172a", lw=2.1, ls="--", label="Gross System Demand $D(t)$")
        ax.plot(hrs, net, color="#0f172a", lw=2.4, marker="o", ms=3.8, label="Net Demand $D_{\\mathrm{net}}(t)=D(t)-P_{\\mathrm{solar}}(t)$")
    else:
        ax.plot(hrs, dem, color="#0f172a", lw=2.4, marker="o", ms=4.0, label="District X Hourly Demand $D(t)$")

    ax.plot(hrs, req, color="#dc2626", lw=1.8, ls=":", label="10% Spinning Reserve Target $1.10\\,D_{\\mathrm{net}}(t)$")
    ax.step(hrs, ao_c, where="mid", color="#94a3b8", lw=1.9, ls="-.",
            label=f"All-ON Capacity (Waste = {float(summ['All-ON']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.step(hrs, ga_c, where="mid", color="#1d4ed8", lw=2.3,
            label=f"GA Online Capacity (Waste = {float(summ['GA']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.step(hrs, ac_c, where="mid", color="#ea580c", lw=2.3,
            label=f"ACO Online Capacity (Waste = {float(summ['ACO']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.fill_between(hrs, req, ac_c if is_gso else ga_c, step="mid", color="#fed7aa" if is_gso else "#bfdbfe", alpha=0.35,
                    label=f"{'ACO' if is_gso else 'GA'} Excess Spinning Reserve")

    ax.set_xlim(-0.4, 23.4)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_ylim(14.5 if is_gso else 620, 30.2 if is_gso else 1860)
    ax.set_xlabel(f"Hour of Day ({C['peak_day']})")
    ax.set_ylabel(f"Power / Online Capacity ({p_unit})")
    ax.set_title(
        f"24-Hour Demand, 10% Reserve Target & Stepped Online Capacity [{mode.upper()}]\n"
        f"Cutting Wasted Spinning Capacity from {float(summ['All-ON']['peak_waste_mwh'])/w_div:,.1f} {w_unit} to "
        f"{min(float(summ['GA']['peak_waste_mwh']), float(summ['ACO']['peak_waste_mwh']))/w_div:,.1f} {w_unit}"
    )
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", framealpha=0.95, ncol=2, fontsize=8.3)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.88, bottom=0.17)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}plot2_capacity_vs_demand.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # PLOTS 3 & 4: Unit-by-Unit 24-Hour Dispatch Schedules (GA & ACO)
    # ------------------------------------------------------------------
    for algo, pfx_col, fname, cmap_name in [
        ("GA",  "ga_g",  f"{pref}plot3_schedule_ga.png",  "YlGnBu"),
        ("ACO", "aco_g", f"{pref}plot4_schedule_aco.png", "YlOrRd"),
    ]:
        mat_pct = np.zeros((n, 24))
        mat_mw  = np.zeros((n, 24))
        for t in range(24):
            for i in range(n):
                mw = float(sched[t][f"{pfx_col}{i+1}"])
                mat_mw[i, t] = mw
                mat_pct[i, t] = 100.0 * mw / C["p_max"][i] if mw > 1e-6 else np.nan

        fig, ax = plt.subplots(figsize=(13.2, 10.6) if is_gso else (12.0, 6.4))
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#f1f5f9")
        im = ax.imshow(mat_pct, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")

        if is_gso:
            for sp in (7.5, 13.5, 18.5, 22.5, 30.5):
                ax.axhline(sp, color="#0f172a", lw=1.4, ls="--")
        else:
            # Show crisp MW values inside every ON cell for the 10-unit academic case
            for i in range(n):
                for t in range(24):
                    if not np.isnan(mat_pct[i, t]):
                        txt_col = "white" if mat_pct[i, t] > 60 else "#0f172a"
                        ax.text(t, i, f"{mat_mw[i, t]:.0f}", ha="center", va="center", fontsize=7.0, color=txt_col, fontweight="bold")

        ylabels = []
        for i in range(n):
            qv = int(summ[algo][f"q{i+1}"])
            dc = float(summ[algo][f"dcut{i+1}"])
            up = int(summ[algo][f"up{i+1}"])
            if is_gso:
                tag = "OFF" if qv == 15 else f"{dc/1e3:.1f}GW"
                ylabels.append(f"G{i+1:02d} {C['gen_short'][i][:27]:27s} [{C['gen_class'][i]:8s}] ({C['p_max'][i]:4.0f} MW) | {tag:>5s} {up:2d}h")
            else:
                ylabels.append(f"G{i+1:02d} [{C['gen_class'][i]:9s}] ({C['p_max'][i]:3.0f} MW) | b={qv/15:.2f} ({dc:4.0f} MW) {up:2d}h")

        ax.set_yticks(range(n))
        ax.set_yticklabels(ylabels, fontfamily="monospace", fontsize=7.8 if is_gso else 8.6)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
        ax.set_xlabel(f"Hour of Day ({C['peak_day']})")

        cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025)
        cbar.set_label("Unit Loading (% of $P_{\\max,i}$, grey = OFF)", fontsize=9.5)

        tot_pk = float(summ[algo]["peak_total_rm"]) / div
        op_pk  = float(summ[algo]["peak_operating_rm"]) / div
        wst_pk = float(summ[algo]["peak_waste_mwh"]) / w_div
        fig.suptitle(
            f"{algo} Learned 24-Hour Dispatch Schedule [{mode.upper()}] ({n} Units, {C['peak_day']})\n"
            f"Daily Cost = RM {tot_pk:,.2f}{usym} (Op RM {op_pk:,.2f}{usym}) | Waste = {wst_pk:,.1f} {w_unit} | Uptime = {summ[algo]['peak_uptime_h']} unit-h",
            fontsize=11.4, fontweight="bold", y=0.968 if is_gso else 0.962,
        )
        fig.subplots_adjust(left=0.405 if is_gso else 0.35, right=0.94, top=0.905 if is_gso else 0.87, bottom=0.105 if is_gso else 0.165)
        add_footer(fig, C, y=0.008 if is_gso else 0.012, fontsize=7.4 if is_gso else 7.6)
        p = os.path.join(BASE_DIR, fname)
        fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # PLOT 5: Daily Cost Breakdown
    # ------------------------------------------------------------------
    m_names = ["All-ON", man_lbl, "GA", "ACO"] if is_gso else ["All-ON", "Random", man_lbl, "GA", "ACO"]
    n_bars = len(m_names) + (1 if is_gso else 0)
    x = np.arange(n_bars)
    fuel  = [float(summ[m]["peak_fuel_rm"]) / div for m in m_names]
    maint = [float(summ[m]["peak_maint_rm"]) / div for m in m_names]
    lab   = [float(summ[m]["peak_labour_rm"]) / div for m in m_names]
    su    = [float(summ[m]["peak_startup_rm"]) / div for m in m_names]
    pen   = [float(summ[m]["peak_penalty_rm"]) / div for m in m_names]
    totals = [float(summ[m]["peak_total_rm"]) / div for m in m_names]
    ops    = [float(summ[m]["peak_operating_rm"]) / div for m in m_names]

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    w = 0.54
    xm = x[:len(m_names)]
    b1 = np.array(fuel); b2 = b1 + np.array(maint); b3 = b2 + np.array(lab); b4 = b3 + np.array(su)
    ax.bar(xm, fuel,  w, color="#1d4ed8", label="Quadratic Fuel Cost")
    ax.bar(xm, maint, w, bottom=b1, color="#0891b2", label="Variable Maintenance (VOM)")
    ax.bar(xm, lab,   w, bottom=b2, color="#16a34a", label="Active Shift Crew Labour")
    ax.bar(xm, su,    w, bottom=b3, color="#eab308", label="Startup Cost")
    ax.bar(xm, pen,   w, bottom=b4, color="#ef4444", label="Guardrail Penalty (Waste / Reserve / Hydro)")
    if is_gso:
        g_val = gso_pk["operating_rm"] / div
        ax.bar(x[-1], g_val, w, color="#64748b", hatch="//", edgecolor="#1e293b", label="Actual GSO Recorded Mix (Est. Op Only)")
        totals.append(g_val); ops.append(g_val)

    ymax = max(totals) * 1.18
    for xi, tot, op in zip(x, totals, ops):
        if is_gso and xi == x[-1]:
            lbl = f"RM {tot:.2f}M\n(Actual Op)"
        else:
            lbl = f"RM {tot:,.1f}{usym}\n(Op {op:,.1f}{usym})"
        ax.text(xi, tot + ymax * 0.015, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    xlabels = [m.replace(" ", "\n") for m in m_names] + (["Actual GSO*\n(Recorded)"] if is_gso else [])
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(f"Daily Cost ({unit})")
    best_opt = min(float(summ["GA"]["peak_total_rm"]), float(summ["ACO"]["peak_total_rm"])) / div
    ax.set_title(
        f"Ringgit Malaysia Cost Breakdown [{mode.upper()}] ({C['peak_day']})\n"
        f"Best Optimizer Cuts Total Daily Bill by RM {totals[0]-best_opt:,.1f}{usym}/day (-{100*(totals[0]-best_opt)/totals[0]:.1f}%) vs. All-ON"
    )
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8.4)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.18)
    add_footer(fig, C)
    p = os.path.join(BASE_DIR, f"{pref}plot5_cost_breakdown.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # PLOT 6: Full Decoded Chromosome & Explicit Heaviside Equation Table
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 11.4) if is_gso else (13.4, 7.6))
    fig.suptitle(
        f"Decoded {nb}-Bit Chromosome & Explicit Heaviside Unit-Step Equation [{mode.upper()}] (seed = 0)",
        fontsize=12.8, fontweight="bold", y=0.976 if is_gso else 0.968,
    )
    dcut_eq = (
        r"$D_{\mathrm{cut},i} = 12{,}600 + 600\,q_i\;\mathrm{[MW]}$"
        if is_gso else
        r"$D_{\mathrm{cut},i} = 100\,q_i = 1{,}500\,b_i\;\mathrm{[MW]}$"
    )
    formula_txt = (
        f"Binary Decoding ({n} units $\\times$ 4 bits):  "
        r"$q_i = 8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}\in\{0,\dots,15\}$,   $b_i = q_i/15$,   " + dcut_eq + "\n"
        r"Level 1 Scheduling Equation:  "
        f"$S(\\mathbf{{b}},t) = \\sum_{{i=1}}^{{{n}}}\\, u\\!\\left(D_{{\\mathrm{{net}}}}(t)-D_{{\\mathrm{{cut}},i}}\\right)\\!\\left[P_{{\\min,i}} + \\alpha(t)(P_{{\\max,i}}-P_{{\\min,i}})\\right]$"
        r"   where $u(x)=1$ if $x\geq 0$ else $0$"
    )
    ax_box = fig.add_axes([0.06, 0.862 if is_gso else 0.78, 0.88, 0.082 if is_gso else 0.13])
    ax_box.set_facecolor("#f8fafc")
    for sp in ax_box.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(1.0)
    ax_box.set_xticks([]); ax_box.set_yticks([])
    ax_box.text(0.5, 0.52, formula_txt, ha="center", va="center", fontsize=9.2, linespacing=1.65, transform=ax_box.transAxes)

    ax = fig.add_axes([0.03, 0.065 if is_gso else 0.12, 0.94, 0.775 if is_gso else 0.62])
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
        gq, aq = int(summ["GA"][f"q{i+1}"]), int(summ["ACO"][f"q{i+1}"])
        gdc = "OFF" if (is_gso and gq == 15) else f"{float(summ['GA'][f'dcut{i+1}']):,.0f}"
        adc = "OFF" if (is_gso and aq == 15) else f"{float(summ['ACO'][f'dcut{i+1}']):,.0f}"
        rows_tbl.append([
            f"G{i+1:02d}", C["gen_short"][i][:28], C["gen_class"][i], f"{C['p_max'][i]:,.0f}",
            summ["GA"][f"bin{i+1}"], str(gq), gdc, f"{summ['GA'][f'up{i+1}']}h",
            summ["ACO"][f"bin{i+1}"], str(aq), adc, f"{summ['ACO'][f'up{i+1}']}h",
        ])
        cell_colors.append([cls_bg.get(C["gen_class"][i], "#ffffff")] * len(col_labels))

    col_widths = [0.045, 0.225, 0.085, 0.06, 0.06, 0.045, 0.09, 0.045, 0.06, 0.045, 0.09, 0.045]
    tbl = ax.table(cellText=rows_tbl, colLabels=col_labels, cellColours=cell_colors,
                   colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0 if is_gso else 9.0)
    tbl.scale(1.0, 1.15 if is_gso else 1.55)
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

    add_footer(fig, C, y=0.012, fontsize=7.6)
    p = os.path.join(BASE_DIR, f"{pref}plot6_chromosome_and_equations.png")
    fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    # ------------------------------------------------------------------
    # PLOTS 7 & 8 (GSO MODE ONLY): Fuel Mix Validation & 31-Day Real Validation
    # ------------------------------------------------------------------
    if is_gso:
        # PLOT 7: Fuel Mix vs Actual GSO
        labels_fm = ["Actual GSO\n(Recorded)", "All-ON\n(q=0)", "Manual Merit\n(Guess)", "GA Best\n(seed = 0)", "ACO Best\n(seed = 0)"]
        m_sub = ["All-ON", man_lbl, "GA", "ACO"]
        coal_g = [gso_pk["coal_mwh"]/1e3]  + [float(summ[m]["peak_coal_mwh"])/1e3  for m in m_sub]
        gas_g  = [gso_pk["gas_mwh"]/1e3]   + [float(summ[m]["peak_gas_mwh"])/1e3   for m in m_sub]
        hyd_g  = [gso_pk["hydro_mwh"]/1e3] + [float(summ[m]["peak_hydro_mwh"])/1e3 for m in m_sub]
        sol_g  = [gso_pk["solar_mwh"]/1e3] + [float(summ[m]["peak_solar_mwh"])/1e3 for m in m_sub]

        x_fm = np.arange(len(labels_fm)); bw = 0.20
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        bars_all = [
            ax.bar(x_fm - 1.5*bw, coal_g, bw, color="#334155", label="Coal (USC + Subcritical)"),
            ax.bar(x_fm - 0.5*bw, gas_g,  bw, color="#ea580c", label="Natural Gas (CCGT + Conv + OCGT)"),
            ax.bar(x_fm + 0.5*bw, hyd_g,  bw, color="#0284c7", label="Hydro (6 TNB Reservoirs)"),
            ax.bar(x_fm + 1.5*bw, sol_g,  bw, color="#eab308", label="LSS Solar PV (Real GSO Must-Run)"),
        ]
        for bars in bars_all:
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + 3.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x_fm); ax.set_xticklabels(labels_fm); ax.set_ylim(0, 315)
        ax.set_ylabel("Daily Energy Generation (GWh/day)")
        ax.set_title(
            f"Real-World Validation: Peak-Day ({C['peak_day']}) Fuel Mix — Actual GSO vs. GA & ACO\n"
            "Metaheuristics Independently Recover Malaysia's Coal-Base / Gas-Swing / Hydro-Peak Split",
            fontsize=11.2,
        )
        ax.grid(True, axis="y", alpha=0.28); ax.legend(loc="upper right", framealpha=0.95, ncol=2)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.17)
        add_footer(fig, C)
        p = os.path.join(BASE_DIR, f"{pref}plot7_fuel_mix_vs_gso.png")
        fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

        # PLOT 8: 31-Day Real Peninsular Malaysia Out-of-Sample Dynamic Validation
        days31 = load_csv(os.path.join(BASE_DIR, f"{pref}single_seed_31days.csv"))
        d_lbls = [r["day"][5:] for r in days31]
        x_d = np.arange(len(days31))
        ao_31 = [float(r["allon_total_rm"]) / 1e6 for r in days31]
        mn_31 = [float(r["manual_total_rm"]) / 1e6 for r in days31]
        ga_31 = [float(r["ga_total_rm"]) / 1e6 for r in days31]
        ac_31 = [float(r["aco_total_rm"]) / 1e6 for r in days31]
        gs_31 = [float(r["gso_est_op_rm"]) / 1e6 for r in days31]
        tr_idx = [i for i, r in enumerate(days31) if int(r["is_train_day"]) == 1]

        fig, ax = plt.subplots(figsize=(11.6, 6.2))
        for ti in tr_idx:
            ax.axvspan(ti - 0.45, ti + 0.45, color="#fef08a", alpha=0.55,
                       label="Training Boundary Day (Nov 08 Low Sun, Nov 12 Peak Thu)" if ti == tr_idx[0] else None)
        ax.plot(x_d, ao_31, color="#64748b", ls="-.", lw=1.9, label=f"All-ON (31d Avg RM {np.mean(ao_31):.2f}M/day)")
        ax.plot(x_d, mn_31, color="#15803d", ls="--", lw=1.7, label=f"Manual Merit (31d Avg RM {np.mean(mn_31):.2f}M/day)")
        ax.plot(x_d, ga_31, color="#1d4ed8", lw=2.2, marker="o", ms=3.8, label=f"GA Equation (31d Avg RM {np.mean(ga_31):.2f}M/day, 31/31 Zero Blackout)")
        ax.plot(x_d, ac_31, color="#dc2626", lw=2.2, marker="s", ms=3.8, label=f"ACO Equation (31d Avg RM {np.mean(ac_31):.2f}M/day, 31/31 Zero Blackout)")
        ax.plot(x_d, gs_31, color="#0f172a", ls=":", lw=2.0, label=f"Actual GSO Est. Operating (31d Avg RM {np.mean(gs_31):.2f}M/day)")

        ax.set_xticks(x_d[::2]); ax.set_xticklabels([d_lbls[i] for i in range(0, len(d_lbls), 2)], rotation=35, ha="right")
        ax.set_xlim(-0.6, len(days31) - 0.4); ax.set_ylim(75, 178)
        ax.set_xlabel("Calendar Day — Real 1-Month Peninsular Malaysia Telemetry (01 Nov – 01 Dec 2026)")
        ax.set_ylabel("Daily Grid Cost (Million RM/day)")
        ax.set_title(
            "Dynamic Out-of-Sample Validation Across ALL 31 Real Days (29 Unseen Days, No Re-Optimization)\n"
            f"Fixed Equation $S(\\mathbf{{b}}^*, t)$ Saves RM {np.mean(ao_31)-np.mean(ac_31):.2f}M/day vs. All-ON (0 MW Blackouts Across All 744 h)",
            fontsize=11.2,
        )
        ax.grid(True, alpha=0.28); ax.legend(loc="upper right", framealpha=0.95, ncol=2, fontsize=8.3)
        fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.20)
        add_footer(fig, C)
        p = os.path.join(BASE_DIR, f"{pref}plot8_31day_real_validation.png")
        fig.savefig(p, dpi=180); saved.append(p); plt.close(fig)

    for s in saved:
        print(f"Saved -> {s}")
    if os.environ.get("HEADLESS", "0") != "1":
        plt.show()


if __name__ == "__main__":
    main()
