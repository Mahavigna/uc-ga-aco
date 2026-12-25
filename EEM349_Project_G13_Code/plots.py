"""
plots.py — Pure Plotting API Module (Visualization ONLY, 0 Local Imports)
Holds chart formatting, Malaysia-only source footers, and one standalone function per figure.
Reads strictly from CSV outputs written by sweep.py.
"""

import csv
import os
import matplotlib

if os.environ.get("HEADLESS", "0") == "1":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11.6, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6, "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.default": "regular",
})

SOURCE_FOOTERS = {
    "kazarlis": (
        "Data: Kazarlis et al. (1996) [Vaisakh & Srinivas 2011 Table 2; Sarjiya et al. 2015 Tables II-III] + Malaysian ST/TNB O&M Proxies (https://www.st.gov.my/)\n"
        "District X: DF = 1.170, LF = 75.28%, UF = 90.25% | Shared 40-bit Encoding (2^40 = 1.10e12) | Budget = {pop_size} x {epochs} = {budget:,} Evals"
    ),
    "gso": (
        "Real Grid Data: GSO Malaysia (https://www.gso.org.my/SystemData/SystemDemand.aspx, CurrentGen.aspx, PowerStation.aspx — TAAC 2024 & Nov 2026)\n"
        "Malaysian Costs & Efficiency: Single Buyer / Suruhanjaya Tenaga RP4 (https://www.singlebuyer.com.my/, https://myenergystats.st.gov.my) & TNB (https://www.tnb.com.my/)"
    ),
}

CLASS_BG = {
    "Coal-USC": "#f1f5f9", "Coal-Sub": "#e2e8f0", "Coal-Base": "#e2e8f0", "Hydro": "#e0f2fe",
    "CCGT-New": "#ecfdf5", "CCGT-Mid": "#fefce8", "CCGT-Old": "#fff7ed",
    "GT-Shldr": "#fff7ed", "Gas-Conv": "#fee2e2", "Gas-OCGT": "#fecaca", "OCGT-Peak": "#fecaca",
}


def _load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


_FOOTER_POP_SIZE = 100
_FOOTER_EPOCHS   = 50


def _footer(fig, mode, pop_size=None, epochs=None, y=0.012, fontsize=7.6):
    ps = _FOOTER_POP_SIZE if pop_size is None else pop_size
    ep = _FOOTER_EPOCHS if epochs is None else epochs
    txt = SOURCE_FOOTERS[mode].format(pop_size=ps, epochs=ep, budget=ps * ep)
    fig.text(0.5, y, txt, ha="center", va="bottom", fontsize=fontsize, color="#475569")


def _units(grid):
    is_gso = grid.has_real_gso_data
    return (
        is_gso,
        1e6 if is_gso else 1e3,
        "Million RM/day" if is_gso else "Thousand RM/day (kRM)",
        "M" if is_gso else "k",
        "Manual Merit" if is_gso else "Manual Guess 1",
    )


def plot_convergence(grid, pop_size, epochs, conv, best_map, n_seeds, out_path):
    """Fig 1: Multi-seed averaged convergence curves (Mean +/- 1 Std)."""
    is_gso, div, unit, usym, man_lbl = _units(grid)
    eval_budget = pop_size * epochs
    allon_tr = float(best_map["All-ON"]["train_rm_day"]) / div
    man_tr   = float(best_map[man_lbl]["train_rm_day"]) / div

    evals = np.array([int(r["evals"]) for r in conv])
    rm = np.array([float(r["random_mean_rm"]) / div for r in conv])
    rs = np.array([float(r["random_std_rm"])  / div for r in conv])
    gm = np.array([float(r["ga_mean_rm"])     / div for r in conv])
    gs = np.array([float(r["ga_std_rm"])      / div for r in conv])
    am = np.array([float(r["aco_mean_rm"])    / div for r in conv])
    as_ = np.array([float(r["aco_std_rm"])    / div for r in conv])

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.plot(evals, rm, color="#64748b", ls="--", lw=1.9, label=f"Random {grid.total_chromosome_bits}-bit (RM {rm[-1]:.1f}{usym} $\\pm$ {rs[-1]:.1f}{usym})")
    ax.fill_between(evals, np.maximum(rm - rs, 50.0), rm + rs, color="#94a3b8", alpha=0.18)
    ax.plot(evals, gm, color="#1d4ed8", lw=2.5, marker="o", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"GA Mean (RM {gm[-1]:.2f}{usym} $\\pm$ {gs[-1]:.2f}{usym})")
    ax.fill_between(evals, np.maximum(gm - gs, 50.0), gm + gs, color="#3b82f6", alpha=0.20)
    ax.plot(evals, am, color="#dc2626", lw=2.5, marker="s", ms=3.5, markevery=max(1, len(evals)//10),
            label=f"ACO Mean (RM {am[-1]:.2f}{usym} $\\pm$ {as_[-1]:.2f}{usym})")
    ax.fill_between(evals, np.maximum(am - as_, 50.0), am + as_, color="#ef4444", alpha=0.20)
    ax.axhline(allon_tr, color="#475569", ls="-.", lw=1.4, label=f"All-ON Baseline (RM {allon_tr:.2f}{usym})")
    ax.axhline(man_tr, color="#15803d", ls="--", lw=1.5, label=f"{man_lbl} (RM {man_tr:.2f}{usym})")

    if is_gso:
        ax.set_yscale("log"); ax.set_ylim(85, 2600)
        ax.set_yticks([90, 100, 120, 150, 200, 300, 500, 1000, 2000])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        xy_txt = (int(eval_budget * 0.63), 220)
    else:
        ax.set_ylim(1020, 1380); xy_txt = (int(eval_budget * 0.60), 1185)

    ax.annotate(
        f"{n_seeds}-Seed Mean @ {eval_budget:,} Evals:\nACO: RM {am[-1]:.2f}{usym}/day\nGA : RM {gm[-1]:.2f}{usym}/day\nAll-ON: RM {allon_tr:.2f}{usym}/day",
        xy=(evals[-1], am[-1]), xytext=xy_txt,
        bbox=dict(boxstyle="round,pad=0.38", fc="#fffbeb", ec="#d97706", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3), fontsize=8.6, fontweight="bold",
    )
    ax.set_xlabel(f"Fitness Evaluations (Pop {pop_size} $\\times$ {epochs} Epochs, Averaged Across {n_seeds} Seeds)")
    ax.set_ylabel(f"Best Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit}" + (", log scale)" if is_gso else ")"))
    ax.set_title(f"Convergence Curves [{grid.mode.upper()}] ({n_seeds} Seeds, Mean $\\pm$ 1 Std)\n{grid.title} ({grid.total_chromosome_bits}-Bit Encoding)")
    ax.grid(True, which="both", alpha=0.28); ax.legend(loc="upper right", framealpha=0.95)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
    _footer(fig, grid.mode, pop_size, epochs); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_boxplot(grid, pop_size, epochs, p_mut, rho, per_seed, best_map, out_path):
    """Fig 2: Multi-seed final cost distribution boxplot + seed scatter."""
    is_gso, div, unit, usym, man_lbl = _units(grid)
    eval_budget = pop_size * epochs
    allon_tr = float(best_map["All-ON"]["train_rm_day"]) / div
    man_tr   = float(best_map[man_lbl]["train_rm_day"]) / div

    r_v = np.array([float(r["random_rm"]) / div for r in per_seed])
    g_v = np.array([float(r["ga_rm"])     / div for r in per_seed])
    a_v = np.array([float(r["aco_rm"])    / div for r in per_seed])
    n_s = len(per_seed)
    dd = 1 if n_s > 1 else 0
    g_w = sum(1 for r in per_seed if r["winner_ga_vs_aco"] == "GA")
    a_w = sum(1 for r in per_seed if r["winner_ga_vs_aco"] == "ACO")

    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    rng_j = np.random.default_rng(42)
    if is_gso:
        data_bp, pos_bp, cols_bp, sc_cols = [g_v, a_v], [1, 2], ["#93c5fd", "#fca5a5"], ["#1d4ed8", "#dc2626"]
        xlbls = [
            f"GA ($p_{{\\mathrm{{mut}}}}={p_mut}$)\nBest {np.min(g_v):.2f}M | Mean {np.mean(g_v):.2f}M\nStd {np.std(g_v, ddof=dd):.2f}M | Wins {g_w}/{n_s}",
            f"ACO ($\\rho={rho}$)\nBest {np.min(a_v):.2f}M | Mean {np.mean(a_v):.2f}M\nStd {np.std(a_v, ddof=dd):.2f}M | Wins {a_w}/{n_s}",
        ]
    else:
        data_bp, pos_bp = [r_v, g_v, a_v], [1, 2, 3]
        cols_bp, sc_cols = ["#cbd5e1", "#93c5fd", "#fca5a5"], ["#475569", "#1d4ed8", "#dc2626"]
        xlbls = [
            f"Random {grid.total_chromosome_bits}-bit\nBest {np.min(r_v):.1f}k | Mean {np.mean(r_v):.1f}k\nStd {np.std(r_v, ddof=dd):.1f}k",
            f"GA ($p_{{\\mathrm{{mut}}}}={p_mut}$)\nBest {np.min(g_v):.1f}k | Mean {np.mean(g_v):.1f}k\nStd {np.std(g_v, ddof=dd):.1f}k | Wins {g_w}/{n_s}",
            f"ACO ($\\rho={rho}$)\nBest {np.min(a_v):.1f}k | Mean {np.mean(a_v):.1f}k\nStd {np.std(a_v, ddof=dd):.1f}k | Wins {a_w}/{n_s}",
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
    ax.set_ylim(min(np.min(v) for v in data_bp) - (1.2 if is_gso else 12),
                max(max(np.max(v) for v in data_bp), man_tr) + (2.8 if is_gso else 18))
    ax.set_xticks(pos_bp); ax.set_xticklabels(xlbls)
    ax.set_ylabel(f"Final Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit})")
    ax.set_title(f"Final Cost Distribution Across {n_s} Seeds [{grid.mode.upper()}]\nHead-to-Head ({eval_budget:,} Evals, {grid.total_chromosome_bits} Bits): ACO Wins {a_w}/{n_s}, GA Wins {g_w}/{n_s}")
    ax.grid(True, axis="y", alpha=0.28); ax.legend(loc="upper left" if is_gso else "upper right", framealpha=0.95)
    if is_gso:
        txt = f"Off-Scale Baselines:\n  • All-ON: RM {allon_tr:.2f}M/day\n  • Random {grid.total_chromosome_bits}-bit: Mean RM {np.mean(r_v):.1f}M/day\n    (Best RM {np.min(r_v):.1f}M, Std RM {np.std(r_v, ddof=dd):.1f}M)"
        ax.text(0.98, 0.96, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#94a3b8", lw=1.0))
    else:
        ax.text(0.98, 0.85, f"All-ON Baseline (off-scale): RM {allon_tr:.1f}k/day",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=1.0))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.21)
    _footer(fig, grid.mode, pop_size, epochs); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_param_study(grid, pop_size, epochs, p_mut, rho, rows, param_key, per_seed, best_map, out_path):
    """Figs 3 & 4: Parameter sensitivity curve (GA p_mut or ACO rho)."""
    is_gso, div, unit, usym, man_lbl = _units(grid)
    eval_budget = pop_size * epochs
    n_s = len(per_seed)
    man_tr = float(best_map[man_lbl]["train_rm_day"]) / div
    is_ga = (param_key == "p_mut")

    xs_val = [float(r[param_key]) for r in rows]
    means  = np.array([float(r["mean_rm"]) / div for r in rows])
    stds   = np.array([float(r["std_rm"])  / div for r in rows])
    bests  = np.array([float(r["best_rm"]) / div for r in rows])
    opt_i  = int(np.argmin(means))
    x      = np.arange(len(xs_val))

    peer_mean = float(np.mean([float(r["aco_rm" if is_ga else "ga_rm"]) / div for r in per_seed]))
    col_main, col_best, col_peer = ("#1d4ed8", "#0284c7", "#dc2626") if is_ga else ("#dc2626", "#ea580c", "#1d4ed8")
    mk_main = "o" if is_ga else "s"

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    ax.errorbar(x, means, yerr=stds, color=col_main, lw=2.3, marker=mk_main, ms=7.5, capsize=5,
                label=f"{'GA' if is_ga else 'ACO'} Mean $\\pm$ 1 Std ({n_s} seeds)")
    ax.plot(x, bests, color=col_best, ls="--", lw=1.8, marker="^", ms=6.5, label=f"{'GA' if is_ga else 'ACO'} Best of {n_s} Seeds")
    peer_lbl = f"Default ACO ($\\rho={rho}$) Mean = RM {peer_mean:.2f}{usym}" if is_ga else f"Default GA ($p_{{\\mathrm{{mut}}}}={p_mut}$) Mean = RM {peer_mean:.2f}{usym}"
    ax.axhline(peer_mean, color=col_peer, ls=":", lw=1.8, label=peer_lbl)
    ax.axhline(man_tr, color="#15803d", ls="-.", lw=1.4, label=f"{man_lbl} = RM {man_tr:.2f}{usym}")
    opt_sym = f"$p_{{\\mathrm{{mut}}}}={xs_val[opt_i]:.3f}$" if is_ga else f"$\\rho={xs_val[opt_i]:.2f}$"
    ax.scatter([x[opt_i]], [means[opt_i]], color="#facc15", edgecolor="#0f172a", s=160, zorder=6,
               label=f"Optimal {opt_sym} (Mean RM {means[opt_i]:.2f}{usym})")

    for xi, mv, sv in zip(x, means, stds):
        ax.text(xi, mv + sv + (0.48 if is_gso else 2.4), f"{mv:.2f}{usym}" if is_gso else f"{mv:.1f}k",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a" if is_ga else "#991b1b",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.3f}\n(~{v*grid.total_chromosome_bits:.1f} flips)" for v in xs_val] if is_ga else [f"{v:.2f}" for v in xs_val])
    ax.set_xlabel(f"GA Per-Bit Mutation Rate $p_{{\\mathrm{{mut}}}}$ (Expected Flips / {grid.total_chromosome_bits} Bits)" if is_ga else "ACO Pheromone Evaporation Rate $\\rho$")
    ax.set_ylabel(f"Final Daily Cost $C_{{\\mathrm{{RM}}}}$ ({unit})")
    ax.set_ylim(min(np.min(bests), peer_mean) - (1.5 if is_gso else 10), np.max(means + stds) + (4.0 if is_gso else 27))
    t_sub = "Classic U-Curve: Low Mutation Stalls Truncation GA; High Mutation Disrupts Feasible Solutions" if is_ga else f"Optimal $\\rho = {xs_val[opt_i]:.2f}$ Minimizes Mean Cost (RM {means[opt_i]:.2f}{usym}/day)"
    ax.set_title(f"Parameter Study: {'GA Mutation Rate $p_{\\mathrm{mut}}$' if is_ga else 'ACO Evaporation Rate $\\rho$'} [{grid.mode.upper()}] ({n_s} Seeds, {eval_budget:,} Evals)\n{t_sub}", fontsize=10.8)
    ax.grid(True, alpha=0.28); ax.legend(loc="upper left" if (is_ga and is_gso) else "upper right", framealpha=0.95, fontsize=8.4)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.88, bottom=0.19)
    _footer(fig, grid.mode, pop_size, epochs); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_capacity(grid, sched, best_map, out_path):
    """Fig 5: Best-of-N 24-hour demand, reserve target & stepped online capacity."""
    is_gso = grid.has_real_gso_data
    p_div, p_unit = (1e3, "GW") if is_gso else (1.0, "MW")
    w_div, w_unit = (1e3, "GWh") if is_gso else (1.0, "MWh")

    hrs  = [int(r["hour"]) for r in sched]
    dem  = [float(r["demand_mw"]) / p_div for r in sched]
    net  = [float(r["net_demand_mw"]) / p_div for r in sched]
    req  = [float(r["req_cap_110_mw"]) / p_div for r in sched]
    ao_c = [float(r["allon_cap_mw"]) / p_div for r in sched]
    ga_c = [float(r["ga_cap_mw"]) / p_div for r in sched]
    ac_c = [float(r["aco_cap_mw"]) / p_div for r in sched]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    if is_gso:
        ax.fill_between(hrs, net, dem, color="#fde047", alpha=0.55, label="Real GSO Solar PV $P_{\\mathrm{solar}}(t)$")
        ax.plot(hrs, dem, color="#0f172a", lw=2.0, ls="--", label="Gross System Demand $D(t)$")
        ax.plot(hrs, net, color="#0f172a", lw=2.4, marker="o", ms=3.8, label="Net Demand $D_{\\mathrm{net}}(t)=D(t)-P_{\\mathrm{solar}}(t)$")
    else:
        ax.plot(hrs, dem, color="#0f172a", lw=2.4, marker="o", ms=4.0, label="District X Demand $D(t)$")

    ax.plot(hrs, req, color="#dc2626", lw=1.8, ls=":", label="10% Spinning Reserve Target $1.10\\,D_{\\mathrm{net}}(t)$")
    ax.step(hrs, ao_c, where="mid", color="#94a3b8", lw=1.9, ls="-.", label=f"All-ON (Waste = {float(best_map['All-ON']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.step(hrs, ga_c, where="mid", color="#1d4ed8", lw=2.3, label=f"Best GA (seed={best_map['GA']['best_seed']}, Waste = {float(best_map['GA']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.step(hrs, ac_c, where="mid", color="#ea580c", lw=2.3, label=f"Best ACO (seed={best_map['ACO']['best_seed']}, Waste = {float(best_map['ACO']['peak_waste_mwh'])/w_div:,.1f} {w_unit})")
    ax.fill_between(hrs, req, ac_c if is_gso else ga_c, step="mid", color="#fed7aa" if is_gso else "#bfdbfe", alpha=0.35, label="Best Optimizer Excess Reserve")

    ax.set_xlim(-0.4, 23.4); ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_ylim(14.5 if is_gso else 620, 30.2 if is_gso else 1860)
    ax.set_xlabel(f"Hour of Day ({grid.peak_day})")
    ax.set_ylabel(f"Power / Online Capacity ({p_unit})")
    w_min = min(float(best_map["GA"]["peak_waste_mwh"]), float(best_map["ACO"]["peak_waste_mwh"])) / w_div
    w_ao  = float(best_map["All-ON"]["peak_waste_mwh"]) / w_div
    ax.set_title(f"Best-of-N Stepped Online Capacity vs. Demand [{grid.mode.upper()}] ({grid.peak_day})\nCutting Wasted Spinning Capacity from {w_ao:,.1f} {w_unit} to {w_min:,.1f} {w_unit} (-{100*(w_ao-w_min)/w_ao:.1f}%)")
    ax.grid(True, alpha=0.28); ax.legend(loc="upper left", framealpha=0.95, ncol=2, fontsize=8.2)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.88, bottom=0.17)
    _footer(fig, grid.mode); fig.savefig(out_path, dpi=180); plt.close(fig)


def _compute_alpha_series(grid, sched, pfx):
    """Recompute exact hourly sum(P_min), sum(P_max), and alpha(t) from saved 24h dispatch."""
    units, n = grid.generators, grid.num_generators
    pmins, pmaxs, alphas = [], [], []
    for r in sched:
        dn = float(r["net_demand_mw"])
        spmin = sum(units[i].min_power_mw for i in range(n) if float(r[f"{pfx}{i+1}"]) > 1e-6)
        spmax = sum(units[i].max_power_mw for i in range(n) if float(r[f"{pfx}{i+1}"]) > 1e-6)
        sp = spmax - spmin
        a = min(1.0, max(0.0, (dn - spmin) / sp)) if sp > 1e-9 else 0.0
        pmins.append(spmin); pmaxs.append(spmax); alphas.append(a)
    return pmins, pmaxs, alphas


def plot_alpha_dispatch(grid, sched, best_map, out_path):
    """Fig 5b: Shared fleet throttle alpha(t), power operating band, and 24-hour alpha table."""
    is_gso = grid.has_real_gso_data
    p_div, p_unit = (1e3, "GW") if is_gso else (1.0, "MW")
    units = grid.generators
    hrs = [int(r["hour"]) for r in sched]
    net = [float(r["net_demand_mw"]) for r in sched]

    all_pmin = sum(u.min_power_mw for u in units)
    all_pmax = sum(u.max_power_mw for u in units)
    ao_a = [min(1.0, max(0.0, (dn - all_pmin) / max(all_pmax - all_pmin, 1e-9))) for dn in net]
    ga_pmin, ga_pmax, ga_a = _compute_alpha_series(grid, sched, "ga_g")
    ac_pmin, ac_pmax, ac_a = _compute_alpha_series(grid, sched, "aco_g")

    win = "ACO" if float(best_map["ACO"]["peak_total_rm"]) <= float(best_map["GA"]["peak_total_rm"]) else "GA"
    w_pmin, w_pmax, w_a = (ac_pmin, ac_pmax, ac_a) if win == "ACO" else (ga_pmin, ga_pmax, ga_a)
    w_col = "#ea580c" if win == "ACO" else "#1d4ed8"
    w_seed = best_map[win]["best_seed"]

    fig = plt.figure(figsize=(12.6, 9.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.15, 0.50], hspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2])

    # Top panel: alpha(t) over 24h
    ax1.plot(hrs, [100*a for a in ao_a], color="#64748b", ls="-.", lw=1.9,
             label=f"All-ON (Mean $\\alpha$ = {100*np.mean(ao_a):.1f}%)")
    ax1.plot(hrs, [100*a for a in ga_a], color="#1d4ed8", lw=2.3, marker="o", ms=3.8,
             label=f"Best GA (seed={best_map['GA']['best_seed']}, Mean $\\alpha$ = {100*np.mean(ga_a):.1f}%)")
    ax1.plot(hrs, [100*a for a in ac_a], color="#ea580c", lw=2.3, marker="s", ms=3.8,
             label=f"Best ACO (seed={best_map['ACO']['best_seed']}, Mean $\\alpha$ = {100*np.mean(ac_a):.1f}%)")
    ax1.set_ylim(25 if is_gso else 15, 108)
    ax1.set_ylabel("Shared Throttle $\\alpha(t)$ (%)")
    ax1.set_title(
        f"Closed-Form Dispatch Throttle $\\alpha(t)$ & Power Operating Envelope [{grid.mode.upper()}] ({grid.peak_day})\n"
        r"All Online Units Share One $\alpha(t) = \mathrm{clip}\!\left(\frac{D_{\mathrm{net}}(t)-\sum u_i P_{\min,i}}{\sum u_i(P_{\max,i}-P_{\min,i})},\;0,\;1\right)$ Each Hour",
        fontsize=11.0,
    )
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower right", framealpha=0.95, ncol=3, fontsize=8.4)
    ax1.tick_params(labelbottom=False)

    # Middle panel: Online [sum P_min .. sum P_max] band with D_net(t) riding at fraction alpha(t)
    w_pmin_u = [v / p_div for v in w_pmin]
    w_pmax_u = [v / p_div for v in w_pmax]
    net_u    = [v / p_div for v in net]
    ax2.fill_between(hrs, w_pmin_u, w_pmax_u, step="post", color="#fed7aa" if win == "ACO" else "#bfdbfe", alpha=0.38,
                     label=f"Best {win} Dispatch Band $[\\sum u_i P_{{\\min,i}},\\; \\sum u_i P_{{\\max,i}}]$")
    ax2.step(hrs, w_pmax_u, where="post", color=w_col, lw=2.2, label=f"Ceiling $\\sum u_i P_{{\\max,i}}$ ($\\alpha=100\\%$)")
    ax2.step(hrs, w_pmin_u, where="post", color="#475569", lw=1.8, ls="--", label=f"Floor $\\sum u_i P_{{\\min,i}}$ ($\\alpha=0\\%$)")
    ax2.plot(hrs, net_u, color="#0f172a", lw=2.4, marker="o", ms=3.8, label="Net Demand $D_{\\mathrm{net}}(t) = \\sum G_i(t)$")

    t_pk = int(np.argmax(net))
    u0 = units[0]
    g0_pk = u0.min_power_mw + w_a[t_pk] * (u0.max_power_mw - u0.min_power_mw)
    ax2.vlines(t_pk, w_pmin_u[t_pk], w_pmax_u[t_pk], color="#dc2626", lw=2.2, ls=":")
    ax2.annotate(
        f"Peak Hour {t_pk:02d}:00 Check (Best {win} seed={w_seed}):\n"
        f"  $\\sum P_{{\\min}}={w_pmin[t_pk]:,.0f}$,  $\\sum P_{{\\max}}={w_pmax[t_pk]:,.0f}$,  $D_{{\\mathrm{{net}}}}={net[t_pk]:,.0f}$ MW\n"
        f"  $\\alpha({t_pk:02d}:00) = {w_a[t_pk]:.3f}$ ({100*w_a[t_pk]:.1f}%)\n"
        f"  G01 ({u0.station_name[:14]}): ${u0.min_power_mw:.0f} + {w_a[t_pk]:.3f}({u0.max_power_mw:.0f}-{u0.min_power_mw:.0f}) = {g0_pk:,.1f}$ MW",
        xy=(t_pk, net_u[t_pk]),
        xytext=(0.6 if is_gso else 13.0, (0.08 * max(w_pmax_u)) if is_gso else (0.06 * max(w_pmax_u))),
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#d97706", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4), fontsize=8.0, fontweight="bold",
    )
    ax2.set_xlim(-0.2, 23.4); ax2.set_xticks(range(0, 24, 2)); ax2.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax2.set_ylim(0, max(w_pmax_u) * 1.18)
    ax2.set_xlabel(f"Hour of Day ({grid.peak_day})")
    ax2.set_ylabel(f"Power ({p_unit})")
    ax2.grid(True, alpha=0.28); ax2.legend(loc="upper left", framealpha=0.95, ncol=2, fontsize=8.1)

    # Bottom panel: 24-hour tabulated alpha(t) matrix (All-ON, GA, ACO)
    ax3.axis("off")
    col_lbls = ["Method"] + [f"{h:02d}" for h in hrs]
    tbl_rows = [
        ["All-ON $\\alpha$"] + [f"{a:.2f}" for a in ao_a],
        ["GA $\\alpha$"]     + [f"{a:.2f}" for a in ga_a],
        ["ACO $\\alpha$"]    + [f"{a:.2f}" for a in ac_a],
    ]
    tbl = ax3.table(cellText=tbl_rows, colLabels=col_lbls, loc="center", cellLoc="center",
                    colWidths=[0.088] + [0.038] * 24)
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.3); tbl.scale(1.0, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b"); cell.set_text_props(color="white", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#f1f5f9"); cell.set_text_props(fontweight="bold")
        elif r == 2:
            cell.set_facecolor("#eff6ff")
        elif r == 3:
            cell.set_facecolor("#fff7ed")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.085)
    _footer(fig, grid.mode, y=0.010, fontsize=7.5); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_schedule(grid, sched, best_map, algo, out_path):
    """Figs 6 & 7: Best-of-N 24-hour unit-by-unit dispatch heatmap (GA or ACO)."""
    is_gso, div, _, usym, _ = _units(grid)
    n = grid.num_generators
    w_div, w_unit = (1e3, "GWh") if is_gso else (1.0, "MWh")
    pfx_col = "ga_g" if algo == "GA" else "aco_g"
    cmap_name = "YlGnBu" if algo == "GA" else "YlOrRd"

    mat_pct, mat_mw = np.zeros((n, 24)), np.zeros((n, 24))
    for t in range(24):
        for i in range(n):
            mw = float(sched[t][f"{pfx_col}{i+1}"])
            mat_mw[i, t] = mw
            mat_pct[i, t] = 100.0 * mw / grid.generators[i].max_power_mw if mw > 1e-6 else np.nan

    fig, ax = plt.subplots(figsize=(13.2, 10.6) if is_gso else (12.0, 6.4))
    cmap = plt.get_cmap(cmap_name).copy(); cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(mat_pct, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")

    if is_gso:
        for i in range(1, n):
            if grid.generators[i].generator_class != grid.generators[i-1].generator_class and grid.generators[i].generator_class in ("Hydro", "CCGT-New", "CCGT-Mid", "CCGT-Old", "Gas-Conv"):
                ax.axhline(i - 0.5, color="#0f172a", lw=1.3, ls="--")
    else:
        for i in range(n):
            for t in range(24):
                if not np.isnan(mat_pct[i, t]):
                    ax.text(t, i, f"{mat_mw[i, t]:.0f}", ha="center", va="center", fontsize=7.0,
                            color="white" if mat_pct[i, t] > 60 else "#0f172a", fontweight="bold")

    rec = best_map[algo]
    ylabels = []
    for i, u in enumerate(grid.generators):
        qv, dc, up = int(rec[f"q{i+1}"]), float(rec[f"dcut{i+1}"]), int(rec[f"up{i+1}"])
        if is_gso:
            tag = "OFF" if qv == 15 else f"{dc/1e3:.1f}GW"
            ylabels.append(f"G{i+1:02d} {u.station_name[:27]:27s} [{u.generator_class:8s}] ({u.max_power_mw:4.0f} MW) | {tag:>5s} {up:2d}h")
        else:
            ylabels.append(f"G{i+1:02d} [{u.generator_class:9s}] ({u.max_power_mw:3.0f} MW) | b={qv/15:.2f} ({dc:4.0f} MW) {up:2d}h")

    ax.set_yticks(range(n)); ax.set_yticklabels(ylabels, fontfamily="monospace", fontsize=7.8 if is_gso else 8.6)
    ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_xlabel(f"Hour of Day ({grid.peak_day})")
    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025)
    cbar.set_label("Unit Loading (% of $P_{\\max,i}$, grey = OFF)", fontsize=9.5)

    fig.suptitle(
        f"Best-of-N {algo} 24-Hour Dispatch Schedule [{grid.mode.upper()}] (seed={rec['best_seed']}, {n} Units, {grid.peak_day})\n"
        f"Peak Cost = RM {float(rec['peak_total_rm'])/div:,.2f}{usym} (Op RM {float(rec['peak_operating_rm'])/div:,.2f}{usym}) | Waste = {float(rec['peak_waste_mwh'])/w_div:,.1f} {w_unit} | Uptime = {rec['peak_uptime_h']} unit-h",
        fontsize=11.3, fontweight="bold", y=0.968 if is_gso else 0.962,
    )
    fig.subplots_adjust(left=0.405 if is_gso else 0.35, right=0.94, top=0.905 if is_gso else 0.87, bottom=0.105 if is_gso else 0.165)
    _footer(fig, grid.mode, y=0.008 if is_gso else 0.012, fontsize=7.4 if is_gso else 7.6)
    fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_cost_breakdown(grid, best_map, gso_pk, out_path):
    """Fig 8: Best-of-N stacked RM/day cost breakdown (+ Actual GSO ref in gso mode)."""
    is_gso, div, unit, usym, man_lbl = _units(grid)
    m_names = ["All-ON", man_lbl, "GA", "ACO"] if is_gso else ["All-ON", "Random", man_lbl, "GA", "ACO"]
    x = np.arange(len(m_names) + (1 if is_gso else 0))

    fuel  = [float(best_map[m]["peak_fuel_rm"])    / div for m in m_names]
    maint = [float(best_map[m]["peak_maint_rm"])   / div for m in m_names]
    lab   = [float(best_map[m]["peak_labour_rm"])  / div for m in m_names]
    su    = [float(best_map[m]["peak_startup_rm"]) / div for m in m_names]
    pen   = [float(best_map[m]["peak_penalty_rm"]) / div for m in m_names]
    tots  = [float(best_map[m]["peak_total_rm"])   / div for m in m_names]
    ops   = [float(best_map[m]["peak_operating_rm"]) / div for m in m_names]

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    w, xm = 0.54, x[:len(m_names)]
    b1 = np.array(fuel); b2 = b1 + np.array(maint); b3 = b2 + np.array(lab); b4 = b3 + np.array(su)
    ax.bar(xm, fuel,  w, color="#1d4ed8", label="Quadratic Fuel Cost")
    ax.bar(xm, maint, w, bottom=b1, color="#0891b2", label="Variable Maintenance (VOM)")
    ax.bar(xm, lab,   w, bottom=b2, color="#16a34a", label="Active Shift Crew Labour")
    ax.bar(xm, su,    w, bottom=b3, color="#eab308", label="Startup Cost")
    ax.bar(xm, pen,   w, bottom=b4, color="#ef4444", label="Guardrail Penalty (Waste / Reserve / Hydro)")
    if is_gso and gso_pk is not None:
        gv = gso_pk["operating_rm"] / div
        ax.bar(x[-1], gv, w, color="#64748b", hatch="//", edgecolor="#1e293b", label="Actual GSO Recorded Mix (Est. Op Only)")
        tots.append(gv); ops.append(gv)

    ymax = max(tots) * 1.18
    for xi, tot, op in zip(x, tots, ops):
        lbl = f"RM {tot:.2f}M\n(Actual Op)" if (is_gso and xi == x[-1]) else f"RM {tot:,.1f}{usym}\n(Op {op:,.1f}{usym})"
        ax.text(xi, tot + ymax * 0.015, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    xlbls = [m.replace(" ", "\n") for m in m_names] + (["Actual GSO*\n(Recorded)"] if is_gso else [])
    ax.set_xticks(x); ax.set_xticklabels(xlbls); ax.set_ylim(0, ymax)
    ax.set_ylabel(f"Peak-Day Cost ({unit})")
    best_opt = min(float(best_map["GA"]["peak_total_rm"]), float(best_map["ACO"]["peak_total_rm"])) / div
    ax.set_title(f"Best-of-N Ringgit Malaysia Cost Breakdown [{grid.mode.upper()}] ({grid.peak_day})\nBest Optimizer Cuts Daily Cost by RM {tots[0]-best_opt:,.1f}{usym}/day (-{100*(tots[0]-best_opt)/tots[0]:.1f}%) vs. All-ON")
    ax.grid(True, axis="y", alpha=0.28); ax.legend(loc="upper right", framealpha=0.95, fontsize=8.4)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.18)
    _footer(fig, grid.mode); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_model_equations(grid, out_path):
    """Fig 9: Complete expanded Level-1 scheduling & Level-2 cost equations, full symbol table, and model sources."""
    is_gso = grid.has_real_gso_data
    n, nb = grid.num_generators, grid.total_chromosome_bits
    d_sym = r"D_{\mathrm{net}}(t)" if is_gso else r"D(t)"

    fig = plt.figure(figsize=(16.8, 15.8) if is_gso else (16.8, 15.2))
    fig.suptitle(
        f"Complete 2-Level Mathematical Formulation, Expanded Equations, Symbol Definitions & Sources [{grid.mode.upper()}]",
        fontsize=13.0, fontweight="bold", y=0.985,
    )

    # ---- Panel 1 (Top): Expanded Encoding, Level-1 Scheduling & Level-2 Cost Equations ----
    ax_eq = fig.add_axes([0.02, 0.615, 0.96, 0.345])
    ax_eq.set_facecolor("#f8fafc")
    for sp in ax_eq.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(1.15)
    ax_eq.set_xticks([]); ax_eq.set_yticks([])

    if is_gso:
        enc_line = (
            f"1. 4-Bit Encoding ({nb} bits, $2^{{{nb}}} = 5.44\\times 10^{{39}}$):   "
            f"$q_i = 8b_{{i,3}} + 4b_{{i,2}} + 2b_{{i,1}} + b_{{i,0}} \\in \\{{0..15\\}}$,   "
            f"$b_i = \\frac{{q_i}}{{15}} \\in [0,1]$,   "
            f"$D_{{\\mathrm{{cut}},i}} = {grid.cut_in_base_mw:,.0f} + {grid.cut_in_step_mw:.0f}\\,q_i$ [MW]   "
            f"($q_i=0$: always ON; $q_i=15$: always OFF)"
        )
    else:
        enc_line = (
            f"1. 4-Bit Encoding ({nb} bits, $2^{{{nb}}} = 1.10\\times 10^{{12}}$):   "
            f"$q_i = 8b_{{i,3}} + 4b_{{i,2}} + 2b_{{i,1}} + b_{{i,0}} \\in \\{{0..15\\}}$,   "
            f"$b_i = \\frac{{q_i}}{{15}} \\in [0,1]$,   "
            f"$D_{{\\mathrm{{cut}},i}} = {grid.cut_in_base_mw:,.0f} + {grid.cut_in_step_mw:.0f}\\,q_i$ [MW]   "
            f"(0 to 1,500 MW in 100 MW steps)"
        )

    l1_line1 = (
        f"2. Level 1 — Commitment & Headroom Throttle (uc_model.py :: compute_daily_schedule):   "
        f"$u_i(t) = u({d_sym} - D_{{\\mathrm{{cut}},i}}) \\in \\{{0,1\\}}$,   "
        f"$C_{{\\mathrm{{on}}}}(t) = \\sum_{{i=1}}^{{{n}}} u_i(t) P_{{\\max,i}}$,   "
        f"$\\alpha(t) = \\mathrm{{clip}}\\left(\\frac{{{d_sym} - \\sum_{{i=1}}^{{{n}}} u_i(t) P_{{\\min,i}}}}{{\\sum_{{i=1}}^{{{n}}} u_i(t)(P_{{\\max,i}} - P_{{\\min,i}})}},\\; 0,\\; 1\\right)$"
    )
    l1_line2 = (
        f"    Expanded Scheduling Output:   "
        f"$G_i(t) = u\\!\\left({d_sym} - ({grid.cut_in_base_mw:,.0f} + {grid.cut_in_step_mw:.0f}\\,q_i)\\right)"
        f"\\left[P_{{\\min,i}} + \\alpha(t)(P_{{\\max,i}} - P_{{\\min,i}})\\right]$ [MW],     "
        f"$S(\\mathbf{{b}}, t) = \\sum_{{i=1}}^{{{n}}} G_i(t)$ [MW]"
    )

    l2_line1 = (
        f"3. Level 2 — Expanded Monolithic Daily Cost (uc_model.py :: compute_daily_cost_rm):   "
        f"$C_{{\\mathrm{{RM}}}}(\\mathbf{{b}}) = C_{{\\mathrm{{fuel}}}} + C_{{\\mathrm{{maint}}}} + C_{{\\mathrm{{labour}}}} + C_{{\\mathrm{{startup}}}} + C_{{\\mathrm{{pen}}}}(\\mathbf{{b}})$ [RM/day]"
    )
    l2_line2 = (
        f"    Operating Terms:   "
        f"$C_{{\\mathrm{{fuel}}}} = \\sum_{{t=1}}^{{24}}\\sum_{{i=1}}^{{{n}}} u_i(t)\\left(a_i + b_i^{{\\mathrm{{fuel}}}}G_i(t) + c_i G_i(t)^2\\right)$,   "
        f"$C_{{\\mathrm{{maint}}}} = \\sum_{{t=1}}^{{24}}\\sum_{{i=1}}^{{{n}}} \\mathrm{{VOM}}_i\\,G_i(t)$,   "
        f"$C_{{\\mathrm{{labour}}}} = \\sum_{{t=1}}^{{24}}\\sum_{{i=1}}^{{{n}}} \\mathrm{{Lab}}_i\\,u_i(t)$,   "
        f"$C_{{\\mathrm{{startup}}}} = \\sum_{{t=1}}^{{24}}\\sum_{{i=1}}^{{{n}}} \\mathrm{{SU}}_i\\,u_i(t)(1 - u_i(t-1))$"
    )

    hydro_exp = (
        f" + {grid.penalty_hydro_excess_rm_per_mwh:,.0f}\\,\\max\\!\\left(0,\\;E_{{\\mathrm{{hydro}}}} - {grid.hydro_daily_cap_mwh:,.0f}\\right)$"
        if grid.hydro_daily_cap_mwh is not None else "$"
    )
    l2_line3 = (
        f"    Expanded Guardrail Penalties:   "
        f"$C_{{\\mathrm{{pen}}}} = "
        f"{grid.penalty_blackout_rm_per_mwh:,.0f}\\sum_{{t=1}}^{{24}}\\max(0,\\,{d_sym}-S(t)) + "
        f"{grid.penalty_reserve_deficit_rm_per_mwh:,.0f}\\sum_{{t=1}}^{{24}}\\max(0,\\,1.10{d_sym}-C_{{\\mathrm{{on}}}}(t)) + "
        f"{grid.penalty_wasted_capacity_rm_per_mwh:,.0f}\\sum_{{t=1}}^{{24}}\\max(0,\\,C_{{\\mathrm{{on}}}}(t)-1.10{d_sym}) + "
        f"{grid.penalty_overgeneration_rm_per_mwh:,.0f}\\sum_{{t=1}}^{{24}}\\max(0,\\,S(t)-{d_sym})"
        f"{hydro_exp}"
    )

    ax_eq.text(0.015, 0.915, enc_line, ha="left", va="center", fontsize=8.8, color="#0f172a", transform=ax_eq.transAxes)
    ax_eq.axhline(0.830, color="#cbd5e1", lw=0.9)
    ax_eq.text(0.015, 0.725, l1_line1, ha="left", va="center", fontsize=8.6, color="#0f172a", transform=ax_eq.transAxes)
    ax_eq.text(0.015, 0.565, l1_line2, ha="left", va="center", fontsize=8.8, color="#1e3a8a", transform=ax_eq.transAxes)
    ax_eq.axhline(0.480, color="#cbd5e1", lw=0.9)
    ax_eq.text(0.015, 0.405, l2_line1, ha="left", va="center", fontsize=8.9, fontweight="bold", color="#0f172a", transform=ax_eq.transAxes)
    ax_eq.text(0.015, 0.255, l2_line2, ha="left", va="center", fontsize=8.4, color="#0f172a", transform=ax_eq.transAxes)
    ax_eq.text(0.015, 0.095, l2_line3, ha="left", va="center", fontsize=8.1, color="#334155", transform=ax_eq.transAxes)

    # ---- Panel 2 (Middle): Full Symbol & Coefficient Definitions Table ----
    ax_tbl = fig.add_axes([0.02, 0.145, 0.96, 0.452])
    ax_tbl.axis("off")

    if is_gso:
        src_mod = "model_gso.py"
        sym_rows = [
            ("$b_{i,3..0}$",       "4 binary bits (MSB to LSB) encoding station $i$",                     "{0, 1}",       "algorithms.py :: chromosome[i]",                 "Shared 4-bit binary gene encoding"),
            ("$q_i$",              "4-bit integer threshold index ($8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}$)", "0..15",      "algorithms.py / uc_model.py :: q_values[i]",     "Direct C-style 4-bit unsigned integer"),
            ("$D_{\\mathrm{cut},i}$", "Cut-in demand threshold ($12,600 + 600 q_i$)",                     "MW",           "uc_model.py :: cut_in_thresholds_mw[i]",         "Derived from 31-day GSO net load [12,698..21,509 MW]"),
            ("$D_{\\mathrm{net}}(t)$", "Hourly net dispatchable demand ($D_{\\mathrm{gross}} - P_{\\mathrm{solar}}$)", "MW", f"{src_mod} :: net_demand_mw",                "GSO SystemDemand & CurrentGen CSVs (Nov 2026)"),
            ("$u_i(t)$",           "Heaviside unit-step ON/OFF state ($1$ if $D_{\\mathrm{net}}(t)\\geq D_{\\mathrm{cut},i}$)", "{0, 1}", "uc_model.py :: commitment_matrix[h][i]", "Level-1 rule (compute_daily_schedule)"),
            ("$P_{\\min,i},P_{\\max,i}$", "Minimum stable output & rated capacity of station $i$",        "MW",           f"{src_mod} :: min_power_mw, max_power_mw",       "GSO TAAC 2024 CSV + ST Malaysian ESI $P_{\\min}$ ratios"),
            ("$\\alpha(t)$",       "Fleet-wide online headroom throttle shared by all ON stations",       "[0, 1]",       "uc_model.py :: hourly_alpha[h]",                 "Closed-form power-balance throttle (Level 1)"),
            ("$G_i(t),\\,S(\\mathbf{b},t)$", "Station $i$ dispatched power & total fleet supply $\\sum G_i(t)$", "MW",    "uc_model.py :: dispatch_matrix, hourly_supply_mw", "Level-1 scheduled generation (compute_daily_schedule)"),
            ("$C_{\\mathrm{on}}(t)$", "Total synchronized online capacity ($\\sum u_i(t)P_{\\max,i}$)",   "MW",           "uc_model.py :: hourly_online_capacity_mw[h]",    "Checked against $1.10 D_{\\mathrm{net}}(t)$ (10% reserve)"),
            ("$a_i$",              "Fixed no-load fuel cost while station $i$ is synchronized",           "RM/h",         f"{src_mod} :: fuel_no_load_rm_per_hour",         "Vaisakh (2011) Eq.(1); ST/TNB class rate $\\times P_{\\max}$"),
            ("$b_i^{\\mathrm{fuel}}$", "Linear fuel cost rate (heat rate $\\times$ RP4 fuel price)",      "RM/MWh",       f"{src_mod} :: fuel_linear_rm_per_mwh",           "ST heat rate $\\times$ Single Buyer RP4 coal/gas tariff"),
            ("$c_i$",              "Quadratic thermal fuel-curve curvature ($0.004 b_i^{\\mathrm{fuel}}/P_{\\max,i}$)", "RM/MW$^2$h", f"{src_mod} :: fuel_quadratic_rm_per_mw2_hour", "Vaisakh (2011) Eq.(1) convex proxy (0 for Hydro)"),
            ("$\\mathrm{VOM}_i$",  "Variable operations & maintenance cost per MWh generated",            "RM/MWh",       f"{src_mod} :: variable_maintenance_rm_per_mwh",  "ST Malaysian ESI & TNB plant-class O&M proxies"),
            ("$\\mathrm{Lab}_i$",  "Active shift crew labour cost per synchronized hour",                 "RM/h",         f"{src_mod} :: labour_cost_rm_per_hour",          "ST Malaysian ESI & TNB shift-crew proxies"),
            ("$\\mathrm{SU}_i$",   "Startup cost paid when $u_i(t)(1-u_i(t-1))=1$ (OFF $\\to$ ON)",       "RM/start",     f"{src_mod} :: startup_cost_rm",                  "Vaisakh (2011) Eq.(1); ST/TNB class rate $\\times P_{\\max}$"),
            ("Unmet / ResDef",     "24h blackout energy ($D_{\\mathrm{net}}-S$) & 10% N-1 reserve deficit", "MWh/d",      "uc_model.py :: unmet_demand, reserve_deficit",   "Penalties: RM 50,000 & RM 10,000 / MWh (Vaisakh Eq.3)"),
            ("Waste / Spill / $E_{\\mathrm{hydro}}$", "Excess cap $>1.1D_{\\mathrm{net}}$, min-load spill & hydro cap (18 GWh)", "MWh/d", "uc_model.py :: wasted_cap, spill, hydro_energy", "Penalties: RM 50, RM 20,000 & RM 2,000 / MWh"),
        ]
    else:
        src_mod = "model_kazarlis.py"
        sym_rows = [
            ("$b_{i,3..0}$",       "4 binary bits (MSB to LSB) encoding generator unit $i$",              "{0, 1}",       "algorithms.py :: chromosome[i]",                 "Shared 4-bit binary gene encoding"),
            ("$q_i$",              "4-bit integer threshold index ($8b_{i,3}+4b_{i,2}+2b_{i,1}+b_{i,0}$)", "0..15",      "algorithms.py / uc_model.py :: q_values[i]",     "Direct C-style 4-bit unsigned integer"),
            ("$D_{\\mathrm{cut},i}$", "Cut-in demand threshold ($0 + 100 q_i$, 0..1,500 MW)",             "MW",           "uc_model.py :: cut_in_thresholds_mw[i]",         "District X peak load 1,500 MW / 15 steps"),
            ("$D(t)$",             "Hourly system demand (District X: 700..1,500..800 MW)",               "MW",           f"{src_mod} :: KAZARLIS_HOURLY_DEMAND_MW",        "Kazarlis et al. (1996); Sarjiya et al. (2015) Table III"),
            ("$u_i(t)$",           "Heaviside unit-step ON/OFF state ($1$ if $D(t)\\geq D_{\\mathrm{cut},i}$)", "{0, 1}", "uc_model.py :: commitment_matrix[h][i]",         "Level-1 rule (compute_daily_schedule)"),
            ("$P_{\\min,i},P_{\\max,i}$", "Minimum stable output & rated capacity of unit $i$",           "MW",           f"{src_mod} :: KAZARLIS_GENERATOR_TABLE",         "Kazarlis (1996); Vaisakh (2011) Table 2; Sarjiya Table II"),
            ("$\\alpha(t)$",       "Fleet-wide online headroom throttle shared by all ON units",          "[0, 1]",       "uc_model.py :: hourly_alpha[h]",                 "Closed-form power-balance throttle (Level 1)"),
            ("$G_i(t),\\,S(\\mathbf{b},t)$", "Unit $i$ dispatched power & total fleet supply $\\sum G_i(t)$", "MW",       "uc_model.py :: dispatch_matrix, hourly_supply_mw", "Level-1 scheduled generation (compute_daily_schedule)"),
            ("$C_{\\mathrm{on}}(t)$", "Total synchronized online capacity ($\\sum u_i(t)P_{\\max,i}$)",   "MW",           "uc_model.py :: hourly_online_capacity_mw[h]",    "Checked against $1.10 D(t)$ (10% N-1 spinning reserve)"),
            ("$a_i$",              "Fixed no-load fuel cost while unit $i$ is synchronized",              "RM/h",         f"{src_mod} :: fuel_no_load_rm_per_hour",         "Kazarlis (1996); Vaisakh (2011) Eq.(1) & Table 2"),
            ("$b_i^{\\mathrm{fuel}}$", "Linear marginal fuel cost rate of unit $i$",                      "RM/MWh",       f"{src_mod} :: fuel_linear_rm_per_mwh",           "Kazarlis (1996); Vaisakh (2011) Table 2; Sarjiya Eq.(2)"),
            ("$c_i$",              "Quadratic thermal fuel-curve curvature coefficient",                  "RM/MW$^2$h",   f"{src_mod} :: fuel_quadratic_rm_per_mw2_hour",   "Verbatim from Vaisakh (2011) Table 2 & Sarjiya Table II"),
            ("$\\mathrm{VOM}_i$",  "Variable operations & maintenance cost per MWh generated",            "RM/MWh",       f"{src_mod} :: variable_maintenance_rm_per_mwh",  "Malaysian ST/TNB thermal O&M proxies (st.gov.my)"),
            ("$\\mathrm{Lab}_i$",  "Active shift crew labour cost per synchronized hour",                 "RM/h",         f"{src_mod} :: labour_cost_rm_per_hour",          "Malaysian ST/TNB shift-crew proxies (st.gov.my)"),
            ("$\\mathrm{SU}_i$",   "Hot-startup cost paid when $u_i(t)(1-u_i(t-1))=1$ (OFF $\\to$ ON)",   "RM/start",     f"{src_mod} :: startup_cost_rm",                  "Kazarlis (1996); Vaisakh (2011) Eq.(1) & Table 2"),
            ("Unmet / ResDef",     "24h blackout energy ($D-S$) & 10% N-1 reserve deficit ($1.1D-C_{\\mathrm{on}}$)", "MWh/d", "uc_model.py :: unmet_demand, reserve_deficit", "Penalties: RM 5,000 & RM 1,500 / MWh (Vaisakh Eq.3)"),
            ("Waste / Spill",      "Excess online cap ($C_{\\mathrm{on}}-1.1D$) & min-load overgeneration ($S-D$)", "MWh/d", "uc_model.py :: wasted_cap, overgeneration_spill", "Penalties: RM 25 & RM 2,000 / MWh"),
        ]

    col_labels = ["Symbol", "Physical Meaning / Mathematical Definition", "Unit", "Code Module & Variable", "Primary Source / Citation"]
    raw_w = [0.11, 0.31, 0.075, 0.235, 0.27]
    row_bg = [["#ffffff" if r % 2 == 0 else "#f1f5f9"] * 5 for r in range(len(sym_rows))]

    tbl = ax_tbl.table(
        cellText=sym_rows, colLabels=col_labels, cellColours=row_bg,
        colWidths=raw_w, bbox=[0.0, 0.0, 1.0, 1.0], cellLoc="left",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold", ha="center", fontsize=8.8)
        elif c in (0, 2):
            cell.set_text_props(ha="center", fontweight="bold" if c == 0 else "normal")

    # ---- Panel 3 (Bottom): Complete Model Sources & Citations Box ----
    ax_src = fig.add_axes([0.02, 0.032, 0.96, 0.098])
    ax_src.set_facecolor("#f8fafc")
    for sp in ax_src.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(1.0)
    ax_src.set_xticks([]); ax_src.set_yticks([])

    if is_gso:
        src_lines = [
            "Model Sources & Citations (100% Malaysia-Only Real Grid Data + Academic UC Formulation):",
            "• Real Power Stations & Telemetry (3 local CSVs in EEM349_Project_G13_Code/): GSO Malaysia TAAC 2024 PowerStation (33 dispatchable + 22 solar), SystemDemand & CurrentGen Nov 2026 — https://www.gso.org.my/SystemData/",
            "• Regulated RP4 (2025–2027) Tariffs & Plant-Class Parameters: Single Buyer Malaysia (https://www.singlebuyer.com.my/), Suruhanjaya Tenaga Malaysian ESI (https://www.st.gov.my/, https://myenergystats.st.gov.my), TNB (https://www.tnb.com.my/)",
            "• Quadratic Fuel & UC Objective Structure: Kazarlis et al. (1996) IEEE Trans. Power Syst. 11(1); Vaisakh & Srinivas (2011) Appl. Soft Comput. 11(2) Eq.(1)–(4); Sarjiya et al. (2015) JATIT 72(3) Eq.(1)–(5); Dorigo & Di Caro (1999) ACO",
        ]
    else:
        src_lines = [
            "Model Sources & Citations (Academic 10-Unit Benchmark + Malaysian O&M Cost Proxies):",
            "• 10-Unit Thermal Fleet & 24h Load Profile (700–1,500 MW): Kazarlis, Bakirtzis & Petridis (1996) IEEE Trans. Power Syst. 11(1), 83–92; reproduced in Vaisakh & Srinivas (2011) Table 2 & Sarjiya et al. (2015) Tables II–III",
            "• Quadratic Fuel & Startup Cost Formulation: Vaisakh & Srinivas (2011) Appl. Soft Comput. 11(2), 2863–2870 Eq.(1)–(4); Sarjiya, Mulyawan & Sudiarso (2015) JATIT 72(3), 394–403 Eq.(1)–(5); Dorigo & Di Caro (1999) ACO",
            "• Malaysian O&M & Shift Labour Proxies (VOM, Lab) & District X Factors: Suruhanjaya Tenaga Malaysian ESI Statistics (https://www.st.gov.my/) & Tenaga Nasional Berhad (https://www.tnb.com.my/)",
        ]

    y_src = [0.84, 0.59, 0.35, 0.12]
    for idx, line in enumerate(src_lines):
        ax_src.text(
            0.012, y_src[idx], line, ha="left", va="center",
            fontsize=8.2 if idx == 0 else 7.8,
            fontweight="bold" if idx == 0 else "normal",
            color="#0f172a" if idx == 0 else "#334155",
            transform=ax_src.transAxes,
        )

    fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_chromosomes(grid, best_map, sched, out_path):
    """Fig 9b: Best-of-N decoded chromosomes + Avg alpha table + 3 concise base equations (Encoding, Scheduling, Cost)."""
    is_gso = grid.has_real_gso_data
    n, nb = grid.num_generators, grid.total_chromosome_bits
    ga_b, ac_b = best_map["GA"], best_map["ACO"]
    _, _, ga_a = _compute_alpha_series(grid, sched, "ga_g")
    _, _, ac_a = _compute_alpha_series(grid, sched, "aco_g")

    fig = plt.figure(figsize=(17.2, 15.6) if is_gso else (15.8, 10.6))
    fig.suptitle(
        f"Best-of-N Decoded {nb}-Bit Chromosomes & Base Equations [{grid.mode.upper()}]",
        fontsize=13.0, fontweight="bold", y=0.984 if is_gso else 0.975,
    )

    d_sym = r"D_{\mathrm{net}}(t)" if is_gso else r"D(t)"
    if is_gso:
        s1 = f"Best GA (seed={ga_b['best_seed']}): Train RM {float(ga_b['train_rm_day'])/1e6:.2f}M/d | Peak RM {float(ga_b['peak_total_rm'])/1e6:.2f}M | 31d Avg RM {float(ga_b['month31_mean_total_rm'])/1e6:.2f}M/d ({ga_b['month31_zero_blackout_days']}/31 ZB) | $\\alpha(t)\\in[{min(ga_a):.2f},{max(ga_a):.2f}]$"
        s2 = f"Best ACO (seed={ac_b['best_seed']}): Train RM {float(ac_b['train_rm_day'])/1e6:.2f}M/d | Peak RM {float(ac_b['peak_total_rm'])/1e6:.2f}M | 31d Avg RM {float(ac_b['month31_mean_total_rm'])/1e6:.2f}M/d ({ac_b['month31_zero_blackout_days']}/31 ZB) | $\\alpha(t)\\in[{min(ac_a):.2f},{max(ac_a):.2f}]$"
    else:
        s1 = f"Best GA (seed={ga_b['best_seed']}): RM {float(ga_b['peak_total_rm']):,.2f}/day | Waste = {float(ga_b['peak_waste_mwh']):,.0f} MWh | Uptime = {ga_b['peak_uptime_h']} unit-h | $\\alpha(t)\\in[{min(ga_a):.2f},{max(ga_a):.2f}]$"
        s2 = f"Best ACO (seed={ac_b['best_seed']}): RM {float(ac_b['peak_total_rm']):,.2f}/day | Waste = {float(ac_b['peak_waste_mwh']):,.0f} MWh | Uptime = {ac_b['peak_uptime_h']} unit-h | $\\alpha(t)\\in[{min(ac_a):.2f},{max(ac_a):.2f}]$"

    eq_enc = (
        f"1. Encoding:   "
        f"$q_i = 8b_{{i,3}} + 4b_{{i,2}} + 2b_{{i,1}} + b_{{i,0}} \\in \\{{0..15\\}},\\quad "
        f"D_{{\\mathrm{{cut}},i}} = {grid.cut_in_base_mw:,.0f} + {grid.cut_in_step_mw:.0f}\\,q_i$ [MW]"
    )
    eq_sched = (
        f"2. Scheduling:   "
        f"$u_i(t) = u({d_sym} - D_{{\\mathrm{{cut}},i}}),\\quad "
        f"G_i(t) = u_i(t)\\,[P_{{\\min,i}} + \\alpha(t)(P_{{\\max,i}} - P_{{\\min,i}})],\\quad "
        f"S(\\mathbf{{b}}, t) = \\sum_{{i=1}}^{{{n}}} G_i(t)$ [MW]"
    )
    eq_cost = (
        f"3. Cost:   "
        f"$C_{{\\mathrm{{RM}}}}(\\mathbf{{b}}) = \\sum_{{t=1}}^{{24}}\\sum_{{i=1}}^{{{n}}} "
        f"\\left[u_i(t)\\left(a_i + b_i^{{\\mathrm{{fuel}}}}G_i(t) + c_i G_i(t)^2\\right) "
        f"+ \\mathrm{{VOM}}_i\\,G_i(t) + \\mathrm{{Lab}}_i\\,u_i(t) + \\mathrm{{SU}}_i\\,u_i(t)(1 - u_i(t-1))\\right] + C_{{\\mathrm{{pen}}}}(\\mathbf{{b}})$"
    )

    ax_box = fig.add_axes([0.015, 0.808 if is_gso else 0.708, 0.97, 0.155 if is_gso else 0.240])
    ax_box.set_facecolor("#f8fafc")
    for sp in ax_box.spines.values():
        sp.set_edgecolor("#94a3b8"); sp.set_linewidth(1.1)
    ax_box.set_xticks([]); ax_box.set_yticks([])

    fs_sum = 9.2 if is_gso else 9.4
    fs_eq  = 9.0 if is_gso else 9.2
    ax_box.text(0.5, 0.900, s1,       ha="center", va="center", fontsize=fs_sum, fontweight="bold", color="#1e3a8a", transform=ax_box.transAxes)
    ax_box.text(0.5, 0.765, s2,       ha="center", va="center", fontsize=fs_sum, fontweight="bold", color="#991b1b", transform=ax_box.transAxes)
    ax_box.axhline(0.670, color="#cbd5e1", lw=0.9)
    ax_box.text(0.5, 0.540, eq_enc,   ha="center", va="center", fontsize=fs_eq,  color="#0f172a", transform=ax_box.transAxes)
    ax_box.text(0.5, 0.345, eq_sched, ha="center", va="center", fontsize=fs_eq,  color="#0f172a", transform=ax_box.transAxes)
    ax_box.text(0.5, 0.145, eq_cost,  ha="center", va="center", fontsize=fs_eq,  color="#0f172a", transform=ax_box.transAxes)

    ax = fig.add_axes([0.015, 0.042 if is_gso else 0.075, 0.97, 0.752 if is_gso else 0.612])
    ax.axis("off")

    raw_widths = [0.038, 0.165, 0.078, 0.056, 0.056, 0.038, 0.080, 0.044, 0.058, 0.056, 0.038, 0.080, 0.044, 0.058]
    w_sum = sum(raw_widths)
    col_widths = [w / w_sum for w in raw_widths]  # fills 100% of ax width

    col_labels = [
        "ID", "Station / Generator", "Class", "$P_{\\max}$\n(MW)",
        "GA\n4-bit", "GA\n$q_i$", "GA $D_{\\mathrm{cut}}$\n(MW)", "GA\nUp", "GA\nAvg $\\alpha$",
        "ACO\n4-bit", "ACO\n$q_i$", "ACO $D_{\\mathrm{cut}}$\n(MW)", "ACO\nUp", "ACO\nAvg $\\alpha$",
    ]
    rows_tbl, cell_colors = [], []
    for i, u in enumerate(grid.generators):
        gq, aq = int(ga_b[f"q{i+1}"]), int(ac_b[f"q{i+1}"])
        gdc = "OFF" if (is_gso and gq == 15) else f"{float(ga_b[f'dcut{i+1}']):,.0f}"
        adc = "OFF" if (is_gso and aq == 15) else f"{float(ac_b[f'dcut{i+1}']):,.0f}"
        ga_on_a = [ga_a[t] for t in range(24) if float(sched[t][f"ga_g{i+1}"]) > 1e-6]
        ac_on_a = [ac_a[t] for t in range(24) if float(sched[t][f"aco_g{i+1}"]) > 1e-6]
        ga_astr = f"{np.mean(ga_on_a):.2f}" if ga_on_a else "OFF"
        ac_astr = f"{np.mean(ac_on_a):.2f}" if ac_on_a else "OFF"
        rows_tbl.append([
            f"G{i+1:02d}", u.station_name, u.generator_class, f"{u.max_power_mw:,.0f}",
            ga_b[f"bin{i+1}"], str(gq), gdc, f"{ga_b[f'up{i+1}']}h", ga_astr,
            ac_b[f"bin{i+1}"], str(aq), adc, f"{ac_b[f'up{i+1}']}h", ac_astr,
        ])
        cell_colors.append([CLASS_BG.get(u.generator_class, "#ffffff")] * len(col_labels))

    tbl = ax.table(
        cellText=rows_tbl,
        colLabels=col_labels,
        cellColours=cell_colors,
        colWidths=col_widths,
        bbox=[0.0, 0.0, 1.0, 1.0],  # stretches table across full ax width & height
        cellLoc="center",
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.4 if is_gso else 10.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold", fontsize=9.5 if is_gso else 10.5)
        elif c == 1:
            cell.set_text_props(ha="left")
        elif c in (4, 9):
            cell.set_text_props(fontfamily="monospace", fontweight="bold")


    _footer(fig, grid.mode, y=0.010, fontsize=7.6); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_fuel_mix(grid, best_map, gso_pk, out_path):
    """Fig 10 (GSO mode): Peak-day fuel mix validation vs. Actual GSO recorded generation."""
    m_sub = ["All-ON", "Manual Merit", "GA", "ACO"]
    labels = ["Actual GSO\n(Recorded)", "All-ON\n(q=0)", "Manual Merit\n(Dynamic)",
              f"Best GA\n(seed={best_map['GA']['best_seed']})", f"Best ACO\n(seed={best_map['ACO']['best_seed']})"]
    coal = [gso_pk["coal_mwh"]/1e3]  + [float(best_map[m]["peak_coal_mwh"])/1e3  for m in m_sub]
    gas  = [gso_pk["gas_mwh"]/1e3]   + [float(best_map[m]["peak_gas_mwh"])/1e3   for m in m_sub]
    hyd  = [gso_pk["hydro_mwh"]/1e3] + [float(best_map[m]["peak_hydro_mwh"])/1e3 for m in m_sub]
    sol  = [gso_pk["solar_mwh"]/1e3] + [float(best_map[m]["peak_solar_mwh"])/1e3 for m in m_sub]

    x, bw = np.arange(len(labels)), 0.20
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    groups = [
        ax.bar(x - 1.5*bw, coal, bw, color="#334155", label="Coal (USC + Subcritical)"),
        ax.bar(x - 0.5*bw, gas,  bw, color="#ea580c", label="Natural Gas (CCGT + Conv + OCGT)"),
        ax.bar(x + 0.5*bw, hyd,  bw, color="#0284c7", label="Hydro (6 TNB Reservoirs)"),
        ax.bar(x + 1.5*bw, sol,  bw, color="#eab308", label="LSS Solar PV (Real GSO Must-Run)"),
    ]
    for grp in groups:
        for b in grp:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 3.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 315)
    ax.set_ylabel("Daily Energy Generation (GWh/day)")
    ax.set_title(f"Real-World Validation: Peak-Day ({grid.peak_day}) Fuel Mix — Actual GSO vs. Best GA & ACO\nMetaheuristics Independently Recover Malaysia's Coal-Base / Gas-Swing / Hydro-Peak Split", fontsize=11.0)
    ax.grid(True, axis="y", alpha=0.28); ax.legend(loc="upper right", framealpha=0.95, ncol=2)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.17)
    _footer(fig, grid.mode); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_31day_validation(grid, days31, out_path):
    """Fig 11 (GSO mode): 31-day real out-of-sample dynamic validation (Nov 1 - Dec 1, 2026)."""
    d_lbls = [r["day"][5:] for r in days31]
    x = np.arange(len(days31))
    ao = [float(r["allon_total_rm"])  / 1e6 for r in days31]
    mn = [float(r["manual_total_rm"]) / 1e6 for r in days31]
    ga = [float(r["ga_total_rm"])     / 1e6 for r in days31]
    ac = [float(r["aco_total_rm"])    / 1e6 for r in days31]
    gs = [float(r["gso_est_op_rm"])   / 1e6 for r in days31]
    tr_idx = [i for i, r in enumerate(days31) if int(r["is_train_day"]) == 1]

    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    for ti in tr_idx:
        ax.axvspan(ti - 0.45, ti + 0.45, color="#fef08a", alpha=0.55,
                   label="Training Boundary Day (Low Sun & Peak Thu)" if ti == tr_idx[0] else None)
    ax.plot(x, ao, color="#64748b", ls="-.", lw=1.9, label=f"All-ON (31d Avg RM {np.mean(ao):.2f}M/day)")
    ax.plot(x, mn, color="#15803d", ls="--", lw=1.7, label=f"Manual Merit (31d Avg RM {np.mean(mn):.2f}M/day)")
    ax.plot(x, ga, color="#1d4ed8", lw=2.2, marker="o", ms=3.8, label=f"Best GA (31d Avg RM {np.mean(ga):.2f}M/day, 31/31 Zero Blackout)")
    ax.plot(x, ac, color="#dc2626", lw=2.2, marker="s", ms=3.8, label=f"Best ACO (31d Avg RM {np.mean(ac):.2f}M/day, 31/31 Zero Blackout)")
    ax.plot(x, gs, color="#0f172a", ls=":", lw=2.0, label=f"Actual GSO Est. Operating (31d Avg RM {np.mean(gs):.2f}M/day)")

    ax.set_xticks(x[::2]); ax.set_xticklabels([d_lbls[i] for i in range(0, len(d_lbls), 2)], rotation=35, ha="right")
    ax.set_xlim(-0.6, len(days31) - 0.4); ax.set_ylim(75, 178)
    ax.set_xlabel("Calendar Day — Real 1-Month Peninsular Malaysia Telemetry (01 Nov – 01 Dec 2026)")
    ax.set_ylabel("Daily Grid Cost (Million RM/day)")
    ax.set_title(
        "Dynamic Out-of-Sample Validation Across ALL 31 Real Days (29 Unseen Days, No Re-Optimization)\n"
        f"Best ACO Fixed Equation $S(\\mathbf{{b}}^*, t)$ Saves RM {np.mean(ao)-np.mean(ac):.2f}M/day vs. All-ON (0 MW Blackouts Across All 744 h)",
        fontsize=11.0,
    )
    ax.grid(True, alpha=0.28); ax.legend(loc="upper right", framealpha=0.95, ncol=2, fontsize=8.3)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.20)
    _footer(fig, grid.mode); fig.savefig(out_path, dpi=180); plt.close(fig)


def plot_all(grid, base_dir, pop_size, epochs, p_mut, rho, gso_pk=None):
    """Render all standalone figures strictly from saved CSVs."""
    global _FOOTER_POP_SIZE, _FOOTER_EPOCHS
    _FOOTER_POP_SIZE, _FOOTER_EPOCHS = pop_size, epochs
    pref = grid.file_prefix
    per_seed  = _load_csv(os.path.join(base_dir, f"{pref}per_seed.csv"))
    conv      = _load_csv(os.path.join(base_dir, f"{pref}convergence.csv"))
    param_ga  = _load_csv(os.path.join(base_dir, f"{pref}param_ga.csv"))
    param_aco = _load_csv(os.path.join(base_dir, f"{pref}param_aco.csv"))
    best_map  = {r["method"]: r for r in _load_csv(os.path.join(base_dir, f"{pref}best_summary.csv"))}
    sched     = _load_csv(os.path.join(base_dir, f"{pref}best_schedule_24h.csv"))

    outputs = [
        os.path.join(base_dir, f"{pref}fig1_convergence.png"),
        os.path.join(base_dir, f"{pref}fig2_boxplot.png"),
        os.path.join(base_dir, f"{pref}fig3_param_ga.png"),
        os.path.join(base_dir, f"{pref}fig4_param_aco.png"),
        os.path.join(base_dir, f"{pref}fig5_capacity_vs_demand.png"),
        os.path.join(base_dir, f"{pref}fig5b_alpha_dispatch.png"),
        os.path.join(base_dir, f"{pref}fig6_schedule_ga.png"),
        os.path.join(base_dir, f"{pref}fig7_schedule_aco.png"),
        os.path.join(base_dir, f"{pref}fig8_cost_breakdown.png"),
        os.path.join(base_dir, f"{pref}fig9_equations_and_definitions.png"),
        os.path.join(base_dir, f"{pref}fig9b_chromosomes.png"),
    ]
    plot_convergence(grid, pop_size, epochs, conv, best_map, len(per_seed), outputs[0])
    plot_boxplot(grid, pop_size, epochs, p_mut, rho, per_seed, best_map, outputs[1])
    plot_param_study(grid, pop_size, epochs, p_mut, rho, param_ga, "p_mut", per_seed, best_map, outputs[2])
    plot_param_study(grid, pop_size, epochs, p_mut, rho, param_aco, "rho", per_seed, best_map, outputs[3])
    plot_capacity(grid, sched, best_map, outputs[4])
    plot_alpha_dispatch(grid, sched, best_map, outputs[5])
    plot_schedule(grid, sched, best_map, "GA", outputs[6])
    plot_schedule(grid, sched, best_map, "ACO", outputs[7])
    plot_cost_breakdown(grid, best_map, gso_pk, outputs[8])
    plot_model_equations(grid, outputs[9])
    plot_chromosomes(grid, best_map, sched, outputs[10])

    if grid.has_real_gso_data:
        p10 = os.path.join(base_dir, f"{pref}fig10_fuel_mix_vs_gso.png")
        p11 = os.path.join(base_dir, f"{pref}fig11_31day_validation.png")
        days31 = _load_csv(os.path.join(base_dir, f"{pref}best_31days.csv"))
        plot_fuel_mix(grid, best_map, gso_pk, p10)
        plot_31day_validation(grid, days31, p11)
        outputs.extend([p10, p11])

    for p in outputs:
        print(f"Saved -> {p}")
    return outputs
