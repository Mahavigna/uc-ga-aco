"""
plotting.py
-----------
Flat procedural Matplotlib plotting functions for the EEM349 GA vs. ACO
Parametric Priority-Rule Unit Commitment study.
Uses non-interactive Agg backend by default when saving figures to disk.
"""

import os
import numpy as np
import matplotlib
if os.environ.get("UC_SHOW_PLOTS", "0") != "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import problem_data as pd_cfg


def plot_convergence(evals, ga_runs, aco_runs, rand_runs, default_cost, exact_opt_cost, out_path):
    """
    Figure 1: Two-panel convergence comparison averaged over all N_SEEDS runs.
      Left:  Mean best J(theta) +/- 1 SD vs. evaluations (shows feasibility escape).
      Right: Mean excess cost above exact 16-bit optimum (J - J*) on log-y scale
             (clearly separates fine-tuning performance of GA, ACO, and Random).
    """
    ga_mat = np.array([r["curve"] for r in ga_runs], dtype=np.float64)
    aco_mat = np.array([r["curve"] for r in aco_runs], dtype=np.float64)
    rnd_mat = np.array([r["curve"] for r in rand_runs], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    series = [
        ("Random 16-bit", rnd_mat, "#7f8c8d", "--"),
        ("ACO (rho=0.15)", aco_mat, "#1f77b4", "-."),
        ("GA (p_mut=0.0625)", ga_mat, "#d62728", "-"),
    ]

    # Panel A: Raw mean best J(theta) +/- 1 SD
    ax = axes[0]
    for label, mat, color, ls in series:
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        ax.plot(evals, mu / 1e3, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax.fill_between(evals, np.maximum(exact_opt_cost, mu - sd) / 1e3, (mu + sd) / 1e3,
                        color=color, alpha=0.14)
    ax.axhline(default_cost / 1e3, color="#2c3e50", linestyle=":", linewidth=1.6,
               label=f"Default theta=(0.5)^4 ({default_cost/1e3:,.1f}k RM, infeasible)")
    ax.axhline(exact_opt_cost / 1e3, color="#27ae60", linestyle="--", linewidth=1.2,
               label=f"Exact 16-bit Opt J* ({exact_opt_cost/1e3:,.2f}k RM)")
    ax.set_title(f"(a) Mean Best Cost J(theta) +/- 1 SD ({len(ga_runs)} Seeds)")
    ax.set_xlabel("Fitness Evaluations")
    ax.set_ylabel("Objective Cost J(theta) [thousand RM]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Log-scale mean excess cost above exact 16-bit optimum (J - J*)
    ax = axes[1]
    eps = 0.05  # small display floor for exact 0.0 RM gap on log axis
    for label, mat, color, ls in series:
        gap_mean = np.maximum(eps, mat.mean(axis=0) - exact_opt_cost)
        gap_med = np.maximum(eps, np.median(mat, axis=0) - exact_opt_cost)
        ax.plot(evals, gap_mean, label=f"{label} (mean gap)", color=color, linestyle=ls, linewidth=2.0)
        ax.plot(evals, gap_med, color=color, linestyle=":", linewidth=1.1, alpha=0.65)
    ax.set_yscale("log")
    ax.set_title("(b) Excess Cost Above Exact 16-bit Optimum (J - J*, Log Scale)")
    ax.set_xlabel("Fitness Evaluations")
    ax.set_ylabel("Mean (solid/dash) & Median (dotted) Gap [RM]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_parameter_study(ga_sweep, aco_sweep, exact_opt_cost, out_path):
    """
    Figure 2: Side-by-side parameter study under identical 900-evaluation budget.
      Left:  GA mutation rate p_mut sweep (mean excess cost + exact-optimum hit rate %).
      Right: ACO evaporation rate rho sweep (mean excess cost + exact-optimum hit rate %).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: GA p_mut
    ax1 = axes[0]
    x_labels = [f"{row['param']:.4g}" for row in ga_sweep]
    x_pos = np.arange(len(x_labels))
    means = np.array([row["mean"] - exact_opt_cost for row in ga_sweep])
    stds = np.array([row["std"] for row in ga_sweep])
    hit_pct = np.array([row["opt_hit_pct"] for row in ga_sweep])

    ax1.bar(x_pos, hit_pct, width=0.52, color="#f5b7b1", edgecolor="#c0392b", alpha=0.85,
            label="Global-Opt Hit Rate (%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0, 126)
    ax1.set_xlabel("GA Bit-Flip Mutation Rate p_mut")
    ax1.set_ylabel("Exact 16-bit Optimum Hit Rate (%)", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax1.set_title("(a) GA Parameter Study: Mutation Rate p_mut (30 Seeds)")
    ax1.grid(True, axis="y", alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.plot(x_pos, np.maximum(0.1, means), color="#2c3e50", marker="o", linewidth=2.0,
               label="Mean Gap (J - J*, RM)")
    ax1_r.set_yscale("log")
    ax1_r.set_ylabel("Mean Excess Cost Above J* [RM, log]", color="#2c3e50")
    for i, (hp, m) in enumerate(zip(hit_pct, means)):
        ax1.text(i, hp + 2.5, f"{hp:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#922b21")
    h1, lb1 = ax1.get_legend_handles_labels()
    h1r, lb1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, lb1 + lb1r, loc="upper center", ncol=2, fontsize=8.0, framealpha=0.92)

    # Panel B: ACO rho
    ax2 = axes[1]
    x_labels2 = [f"{row['param']:.2f}" for row in aco_sweep]
    x_pos2 = np.arange(len(x_labels2))
    means2 = np.array([row["mean"] - exact_opt_cost for row in aco_sweep])
    hit_pct2 = np.array([row["opt_hit_pct"] for row in aco_sweep])

    ax2.bar(x_pos2, hit_pct2, width=0.52, color="#aed6f1", edgecolor="#1f77b4", alpha=0.85,
            label="Global-Opt Hit Rate (%)")
    ax2.set_xticks(x_pos2)
    ax2.set_xticklabels(x_labels2)
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("ACO Evaporation Rate rho")
    ax2.set_ylabel("Exact 16-bit Optimum Hit Rate (%)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_title("(b) ACO Parameter Study: Evaporation Rate rho (30 Seeds)")
    ax2.grid(True, axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(x_pos2, np.maximum(0.1, means2), color="#2c3e50", marker="s", linewidth=2.0,
               label="Mean Gap (J - J*, RM)")
    ax2_r.set_yscale("log")
    ax2_r.set_ylabel("Mean Excess Cost Above J* [RM, log]", color="#2c3e50")
    for i, hp in enumerate(hit_pct2):
        ax2.text(i, hp + 2.5, f"{hp:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#154360")
    h2, lb2 = ax2.get_legend_handles_labels()
    h2r, lb2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, lb2 + lb2r, loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_best_schedule(details, title_suffix, out_path):
    """
    Figure 3: Engineering dashboard of the best discovered 24-hour UC schedule.
      Top-left:     10x24 ON/OFF commitment grid.
      Top-right:    Committed capacity vs. Demand & Demand + 10% Reserve.
      Bottom-full:  Actual duty cycle r_g vs. class-balanced target r_g_target.
    """
    u_mat = np.array(details["u_sched"], dtype=int).T  # shape (10, 24)
    hrs = np.arange(1, pd_cfg.HOURS + 1)

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85])

    # Panel A: 10x24 ON/OFF grid
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(u_mat, aspect="auto", cmap="Greens", interpolation="nearest", vmin=0, vmax=1)
    ax1.set_title(f"(a) Optimal 24-Hour ON/OFF Schedule ({title_suffix})")
    ax1.set_xlabel("Hour (1..24)")
    ax1.set_ylabel("Thermal Generator")
    ax1.set_xticks(np.arange(0, 24, 2))
    ax1.set_xticklabels([str(h) for h in range(1, 25, 2)])
    ax1.set_yticks(range(pd_cfg.N_GEN))
    ax1.set_yticklabels([f"G{g+1} ({int(pd_cfg.P_MAX[g])}MW)" for g in range(pd_cfg.N_GEN)], fontsize=8.5)
    # Mark startups with a subtle red dot
    prev_u = pd_cfg.INIT_STATE[:]
    for t in range(pd_cfg.HOURS):
        for g in range(pd_cfg.N_GEN):
            if u_mat[g, t] == 1 and prev_u[g] == 0:
                ax1.plot(t, g, marker="o", markersize=4.5, color="#e74c3c")
            prev_u[g] = u_mat[g, t]

    # Panel B: Committed capacity vs load + reserve
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(hrs, pd_cfg.DEMAND, marker="o", markersize=4, color="#1f77b4", label="Demand D_t (MW)")
    ax2.plot(hrs, pd_cfg.REQ_CAP, linestyle="--", color="#e67e22", linewidth=1.8,
             label="Required D_t + 10% Reserve")
    ax2.step(hrs, details["hourly_cap"], where="mid", color="#27ae60", linewidth=2.2,
             label="Committed P_max (MW)")
    ax2.axhline(pd_cfg.TOTAL_INSTALLED_CAP, color="#7f8c8d", linestyle=":", linewidth=1.1,
                label=f"Installed Fleet Cap ({int(pd_cfg.TOTAL_INSTALLED_CAP)} MW)")
    ax2.set_title("(b) Online Capacity vs. Hourly Demand & 10% Spinning Reserve")
    ax2.set_xlabel("Hour (1..24)")
    ax2.set_ylabel("Power [MW]")
    ax2.set_xticks(range(1, 25, 2))
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.0, loc="lower right")

    # Panel C: Actual vs Target duty cycle across all 10 units
    ax3 = fig.add_subplot(gs[1, :])
    g_idx = np.arange(pd_cfg.N_GEN)
    width = 0.36
    ax3.bar(g_idx - width / 2, pd_cfg.R_TARGET, width=width, color="#bdc3c7", edgecolor="#7f8c8d",
            label="Target Duty Cycle r_g_target")
    ax3.bar(g_idx + width / 2, details["r_final"], width=width, color="#2e86c1", edgecolor="#1b4f72",
            label="Achieved Duty Cycle r_g")
    for g in range(pd_cfg.N_GEN):
        ax3.text(g + width / 2, details["r_final"][g] + 0.02, f"{details['r_final'][g]:.2f}",
                 ha="center", va="bottom", fontsize=8.0, color="#1b4f72")
    ax3.set_title(
        f"(c) Duty-Cycle Tracking Across Fleet  |  "
        f"Fuel+SU={details['monetary_cost']:,.1f} RM, Switches={details['total_switches']}, "
        f"Sum(r_g - r_target)^2={details['duty_sq_err']:.5f}, Deficit={details['deficit_mw']:.1f} MW"
    )
    ax3.set_xticks(g_idx)
    ax3.set_xticklabels([f"G{g+1}\n({int(pd_cfg.P_MAX[g])}MW)" for g in range(pd_cfg.N_GEN)])
    ax3.set_ylim(0, 1.18)
    ax3.set_ylabel("24-Hour On-Time Fraction")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=9.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_penalty_sensitivity(regime_rows, out_path):
    """
    Figure 4: Sensitivity to penalty weights (w_sw, w_duty).
      Left:  Pareto trade-off between Monetary Cost (Fuel+SU) and Duty-Cycle Error.
      Right: GA vs. ACO exact-optimum hit rate across the 4 penalty regimes.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Panel A: Pareto trade-off curve
    ax = axes[0]
    mon = [r["opt_monetary_cost"] for r in regime_rows]
    derr = [r["opt_duty_sq_err"] for r in regime_rows]
    sws = [r["opt_switches"] for r in regime_rows]
    labels = [r["regime"] for r in regime_rows]

    ax.plot(derr, [m / 1e3 for m in mon], marker="o", linewidth=2.0, markersize=8, color="#8e44ad")
    offsets = {
        "Strict Wear": (10, 4),
        "Balanced (Main)": (8, 8),
        "Moderate Wear": (8, 8),
        "Pure Economic": (-72, 16),
    }
    for x, y, lb, sw in zip(derr, mon, labels, sws):
        dx, dy = offsets.get(lb, (6, 6))
        ax.annotate(
            f"{lb}\n(sw={sw})",
            xy=(x, y / 1e3),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
        )
    ax.set_xlim(min(derr) - 0.002, max(derr) + 0.003)
    ax.set_ylim(min(mon) / 1e3 - 0.4, max(mon) / 1e3 + 0.7)
    ax.set_title("(a) Pareto Trade-Off Under Varying (w_sw, w_duty)")
    ax.set_xlabel("Duty-Cycle Squared Error sum((r_g - r_target)^2)")
    ax.set_ylabel("Monetary Fuel + Startup Cost [thousand RM]")
    ax.grid(True, alpha=0.3)

    # Panel B: GA vs ACO hit rate across regimes
    ax2 = axes[1]
    x_pos = np.arange(len(labels))
    w = 0.35
    ga_hits = [r["ga_opt_hit_pct"] for r in regime_rows]
    aco_hits = [r["aco_opt_hit_pct"] for r in regime_rows]
    ax2.bar(x_pos - w / 2, ga_hits, width=w, color="#d62728", alpha=0.85, label="GA (p_mut=0.0625)")
    ax2.bar(x_pos + w / 2, aco_hits, width=w, color="#1f77b4", alpha=0.85, label="ACO (rho=0.15)")
    for i, (gh, ah) in enumerate(zip(ga_hits, aco_hits)):
        ax2.text(i - w / 2, gh + 2, f"{gh:.0f}%", ha="center", va="bottom", fontsize=8.5)
        ax2.text(i + w / 2, ah + 2, f"{ah:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=12, ha="right")
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Exact 16-bit Optimum Hit Rate (%)")
    ax2.set_title("(b) Optimizer Robustness Across Penalty Regimes")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_bit_diagnostics(ga_runs, aco_runs, exact_opt_bit_freq, n_opt_states, out_path):
    """
    Figure 5: Diagnostic comparison of terminal bit-1 probabilities across bit slots b0..b15.
    Shows why GA locks tightly onto coupled 4-bit parameter slices while ACO's
    univariate bit weights stay diffused near 0.5 due to low deposit contrast & epistasis.
    """
    ga_p1 = np.mean([r["final_bit_freq"] for r in ga_runs], axis=0)
    aco_p1 = np.mean([r["final_p1"] for r in aco_runs], axis=0)
    slots = np.arange(pd_cfg.N_BITS)

    fig, ax = plt.subplots(figsize=(12.0, 4.9))
    w = 0.34
    ax.bar(slots - w / 2, ga_p1, width=w, color="#d62728", alpha=0.82,
           label="GA Terminal Pop Bit-1 Freq (30-seed mean)")
    ax.bar(slots + w / 2, aco_p1, width=w, color="#1f77b4", alpha=0.82,
           label="ACO Terminal P(b_j=1) = w1/(w0+w1) (30-seed mean)")
    ax.scatter(slots, exact_opt_bit_freq, color="#27ae60", marker="D", s=70, zorder=5,
               edgecolor="#145a32", linewidth=0.7,
               label=f"Exact Global-Optimal Set Bit-1 Freq (n={n_opt_states} opt states)")

    # Mark 4-bit parameter slice boundaries
    for cut in (3.5, 7.5, 11.5):
        ax.axvline(cut, color="#2c3e50", linestyle="--", linewidth=1.1, alpha=0.6)
    ax.axhline(0.5, color="#7f8c8d", linestyle=":", linewidth=1.0)

    for k, name in enumerate(["theta_1 (b_hat)", "theta_2 (SU_hat)", "theta_3 (persist)", "theta_4 (duty)"]):
        ax.text(k * 4 + 1.5, 1.06, name, ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    ax.set_xticks(slots)
    ax.set_xticklabels([f"b{j}" for j in range(pd_cfg.N_BITS)])
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel("Bit Slot Index (MSB to LSB within each 4-bit weight slice)")
    ax.set_ylabel("Mean Probability / Frequency of Bit = 1")
    ax.set_title("Mechanism Diagnostic: GA Coupled-Schema Convergence vs. ACO Independent Bit Marginals", pad=28)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
