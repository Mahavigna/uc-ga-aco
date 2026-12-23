"""
run_experiments.py
------------------
Main procedural experiment runner for the EEM349 GA vs. ACO Parametric
Priority-Rule Unit Commitment mini-project.

Usage:
  python3 run_experiments.py          # Full 30-seed benchmark, parameter studies,
                                      # penalty sensitivity, CSV/JSON & 5 figures.
  python3 run_experiments.py --demo   # Single-seed live progress walkthrough for
                                      # PO5 demo video / interactive verification.
"""

import csv
import json
import os
import sys
import numpy as np
from scipy import stats

# Allow running from workspace root or from inside uc_ga_aco/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import problem_data as pd_cfg
from uc_simulator import (
    bits_to_str,
    decode_bits_to_ints,
    decode_bits_to_theta,
    exact_16bit_grid_search,
    simulate_uc,
    verify_lambda_ed_gap,
    verify_schedule_constraints,
)
from baselines import run_default_theta, run_random_search
from ga_solver import run_ga
from aco_solver import run_aco
from plotting import (
    plot_best_schedule,
    plot_bit_diagnostics,
    plot_convergence,
    plot_parameter_study,
    plot_penalty_sensitivity,
)

RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def summarize_runs(label, runs, exact_opt_cost, w_sw=pd_cfg.DEFAULT_W_SW, w_duty=pd_cfg.DEFAULT_W_DUTY):
    """Compute exact summary statistics across independent random seeds."""
    costs = np.array([r["best_cost"] for r in runs], dtype=np.float64)
    times = np.array([r["runtime_s"] for r in runs], dtype=np.float64)
    n_runs = len(runs)
    n_feas = sum(
        1 for r in runs
        if simulate_uc(r["best_theta"], w_sw=w_sw, w_duty=w_duty, return_feas=True)[1]
    )
    n_opt = int(np.sum(costs <= exact_opt_cost + 1.0))
    best_run = min(runs, key=lambda r: r["best_cost"])
    return {
        "method": label,
        "n_seeds": n_runs,
        "budget": runs[0]["n_evals"],
        "best": float(costs.min()),
        "mean": float(costs.mean()),
        "median": float(np.median(costs)),
        "std": float(costs.std(ddof=1)) if n_runs > 1 else 0.0,
        "worst": float(costs.max()),
        "mean_gap_rm": float(costs.mean() - exact_opt_cost),
        "feasible_count": n_feas,
        "feasible_pct": 100.0 * n_feas / n_runs,
        "opt_hit_count": n_opt,
        "opt_hit_pct": 100.0 * n_opt / n_runs,
        "mean_runtime_s": float(times.mean()),
        "best_bits": bits_to_str(best_run["best_bits"]),
        "best_theta": [round(x, 4) for x in best_run["best_theta"]],
    }


def write_csv(path, rows):
    """Write a list of flat dicts to CSV."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_demo_mode(seed=42):
    """Clean, live iteration-by-iteration walkthrough suitable for PO5 demo video."""
    print("=" * 78)
    print("EEM349 DEMO MODE: Parametric Priority-Rule Unit Commitment (GA vs. ACO)")
    print(f"Budget = {pd_cfg.POP_SIZE} x {pd_cfg.N_ITERS} = {pd_cfg.EVAL_BUDGET} evals | Seed = {seed}")
    print(f"Penalty weights: w_sw = {pd_cfg.DEFAULT_W_SW:.0f} RM/switch, "
          f"w_duty = {pd_cfg.DEFAULT_W_DUTY:,.0f} RM")
    print("=" * 78)

    def_res = run_default_theta()
    d_det = def_res["details"]
    print("\n[1] Fixed Baseline theta = (0.5, 0.5, 0.5, 0.5):")
    print(f"    J = {d_det['total_cost']:,.2f} RM | Fuel+SU = {d_det['monetary_cost']:,.2f} RM | "
          f"Switches = {d_det['total_switches']} | DutyErr = {d_det['duty_sq_err']:.5f} | "
          f"Deficit = {d_det['deficit_mw']:.1f} MW (Feasible={d_det['feasible']})")

    print("\n[2] Running Random 16-bit Search Baseline...")
    rnd_res = run_random_search(seed)
    print(f"    Random Best J = {rnd_res['best_cost']:,.2f} RM | bits = {bits_to_str(rnd_res['best_bits'])} | "
          f"time = {rnd_res['runtime_s']:.4f} s")

    print("\n[3] Running Genetic Algorithm (GA)...")
    ga_res = run_ga(seed, verbose=True)

    print("\n[4] Running Ant Colony Optimization (ACO)...")
    aco_res = run_aco(seed, verbose=True)

    print("\n[5] Single-Seed Comparison & Constraint Audit:")
    for name, res in [("Random", rnd_res), ("ACO", aco_res), ("GA", ga_res)]:
        det = simulate_uc(res["best_theta"], return_details=True)
        ok, audit = verify_schedule_constraints(det)
        print(f"  {name:6s} | J={det['total_cost']:10.2f} RM | Fuel+SU={det['monetary_cost']:9.2f} RM | "
              f"SW={det['total_switches']:2d} | DutySq={det['duty_sq_err']:.5f} | "
              f"AllHardConstraintsOK={ok} | time={res['runtime_s']:.4f}s")


def run_full_experiments():
    """Execute the complete reproducible experimental suite and save all tables/figures."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    evals = np.arange(1, pd_cfg.N_ITERS + 1) * pd_cfg.POP_SIZE

    print("=" * 84)
    print("EEM349 MINI PROJECT: GA vs. ACO ON PARAMETRIC PRIORITY-RULE UNIT COMMITMENT")
    print(f"Encoding: 16 bits -> 4 weights theta in [0,1]^4 (4-bit uint / 15)")
    print(f"Budget:   POP={pd_cfg.POP_SIZE} x ITERS={pd_cfg.N_ITERS} = {pd_cfg.EVAL_BUDGET} evals/run "
          f"({100.0 * pd_cfg.EVAL_BUDGET / 65536.0:.2f}% of 2^16 space)")
    print(f"Seeds:    {pd_cfg.N_SEEDS} independent seeds ({pd_cfg.SEEDS[0]}..{pd_cfg.SEEDS[-1]})")
    print(f"Penalties: w_sw={pd_cfg.DEFAULT_W_SW:.0f} RM/switch, "
          f"w_duty={pd_cfg.DEFAULT_W_DUTY:,.0f} RM, w_def={pd_cfg.DEFAULT_W_DEFICIT:,.0f} RM/MW")
    print("=" * 84)

    # ------------------------------------------------------------------
    # 1. Exact 16-bit Landscape Reference Audit (post-hoc verification only)
    # ------------------------------------------------------------------
    print("\n[Step 1] Auditing full 2^16 = 65,536 parametric landscape (post-hoc reference)...")
    grid_ref = exact_16bit_grid_search()
    exact_opt_cost = grid_ref["best_cost"]
    exact_det = grid_ref["best_details"]
    hard_ok, hard_audit = verify_schedule_constraints(exact_det)
    exact_lambda_fuel = verify_lambda_ed_gap(exact_det["u_sched"])
    ed_gap_rm = exact_det["fuel_cost"] - exact_lambda_fuel
    if abs(ed_gap_rm) < 1e-6:
        ed_gap_rm = 0.0
    ed_gap_pct = 100.0 * ed_gap_rm / exact_lambda_fuel

    print(f"  Sweep time:          {grid_ref['sweep_time_s']:.2f} s")
    print(f"  Feasible states:     {grid_ref['feasible_count']}/65536 ({grid_ref['feasible_pct']:.2f}%)")
    print(f"  Global-opt states:   {grid_ref['n_global_opt_states']}/65536 ({grid_ref['global_opt_pct']:.4f}%)")
    print(f"  Unique J levels:     {grid_ref['unique_cost_levels']} | Hamming-1 local optima: {grid_ref['n_local_optima']}")
    print(f"  Exact 16-bit Opt J*: {exact_opt_cost:,.2f} RM | q*={grid_ref['best_ints']} | "
          f"bits={bits_to_str(grid_ref['best_bits'])}")
    print(f"  Breakdown at J*:     Fuel={exact_det['fuel_cost']:,.2f} + SU={exact_det['startup_cost']:,.2f} "
          f"= {exact_det['monetary_cost']:,.2f} RM | SW={exact_det['total_switches']} | "
          f"DutySq={exact_det['duty_sq_err']:.5f} | Deficit={exact_det['deficit_mw']:.1f} MW")
    print(f"  Hard constraints OK: {hard_ok} ({hard_audit})")
    print(f"  Merit-order vs exact quadratic lambda-ED fuel gap: "
          f"{ed_gap_rm:+.2f} RM ({ed_gap_pct:+.4f}%)")

    # ------------------------------------------------------------------
    # 2. Main 30-Seed Comparison (Identical 900-Evaluation Budget)
    # ------------------------------------------------------------------
    print("\n[Step 2] Running main 30-seed comparison (Default, Random, ACO, GA)...")
    def_res = run_default_theta()
    rand_runs = [run_random_search(s) for s in pd_cfg.SEEDS]
    aco_runs = [run_aco(s) for s in pd_cfg.SEEDS]
    ga_runs = [run_ga(s) for s in pd_cfg.SEEDS]

    main_rows = [
        {
            "method": def_res["method"],
            "n_seeds": 1,
            "budget": 1,
            "best": def_res["best_cost"],
            "mean": def_res["best_cost"],
            "median": def_res["best_cost"],
            "std": 0.0,
            "worst": def_res["best_cost"],
            "mean_gap_rm": def_res["best_cost"] - exact_opt_cost,
            "feasible_count": 1 if def_res["details"]["feasible"] else 0,
            "feasible_pct": 100.0 if def_res["details"]["feasible"] else 0.0,
            "opt_hit_count": 0,
            "opt_hit_pct": 0.0,
            "mean_runtime_s": def_res["runtime_s"],
            "best_bits": "continuous (0.5)^4",
            "best_theta": [0.5, 0.5, 0.5, 0.5],
        },
        summarize_runs("Random 16-bit", rand_runs, exact_opt_cost),
        summarize_runs(f"ACO (rho={pd_cfg.ACO_DEFAULT_RHO})", aco_runs, exact_opt_cost),
        summarize_runs(f"GA (pm={pd_cfg.GA_DEFAULT_P_MUT:.4f})", ga_runs, exact_opt_cost),
    ]

    print(f"\n  {'Method':<20} {'Best (RM)':>11} {'Mean (RM)':>11} {'Std (RM)':>9} "
          f"{'MeanGap':>9} {'OptHit':>8} {'Feas':>6} {'Time(s)':>8}")
    print("  " + "-" * 86)
    for r in main_rows:
        print(
            f"  {r['method']:<20} {r['best']:11.2f} {r['mean']:11.2f} {r['std']:9.2f} "
            f"{r['mean_gap_rm']:9.2f} {r['opt_hit_pct']:7.1f}% {r['feasible_pct']:5.0f}% "
            f"{r['mean_runtime_s']:8.4f}"
        )

    # Paired Wilcoxon signed-rank tests (two-sided, paired across identical seeds 0..29)
    ga_c = np.array([r["best_cost"] for r in ga_runs])
    aco_c = np.array([r["best_cost"] for r in aco_runs])
    rnd_c = np.array([r["best_cost"] for r in rand_runs])

    w_ga_rnd = stats.wilcoxon(ga_c, rnd_c)
    w_aco_rnd = stats.wilcoxon(aco_c, rnd_c)
    w_ga_aco = stats.wilcoxon(ga_c, aco_c)
    stat_tests = {
        "GA_vs_Random_wilcoxon_p": float(w_ga_rnd.pvalue),
        "ACO_vs_Random_wilcoxon_p": float(w_aco_rnd.pvalue),
        "GA_vs_ACO_wilcoxon_p": float(w_ga_aco.pvalue),
    }
    print("\n  Paired Wilcoxon Signed-Rank Tests (30 seeds, alpha = 0.05):")
    print(f"    GA  vs Random : p = {w_ga_rnd.pvalue:.4e}")
    print(f"    ACO vs Random : p = {w_aco_rnd.pvalue:.4e}")
    print(f"    GA  vs ACO    : p = {w_ga_aco.pvalue:.4e}")

    # Save per-seed raw results & main summary CSV
    per_seed_rows = []
    for i, s in enumerate(pd_cfg.SEEDS):
        per_seed_rows.append({
            "seed": s,
            "random_cost": rand_runs[i]["best_cost"],
            "aco_cost": aco_runs[i]["best_cost"],
            "ga_cost": ga_runs[i]["best_cost"],
            "random_time_s": rand_runs[i]["runtime_s"],
            "aco_time_s": aco_runs[i]["runtime_s"],
            "ga_time_s": ga_runs[i]["runtime_s"],
            "ga_best_bits": bits_to_str(ga_runs[i]["best_bits"]),
            "aco_best_bits": bits_to_str(aco_runs[i]["best_bits"]),
        })
    write_csv(os.path.join(RESULTS_DIR, "main_summary.csv"), main_rows)
    write_csv(os.path.join(RESULTS_DIR, "per_seed_results.csv"), per_seed_rows)

    # ------------------------------------------------------------------
    # 3. Parameter Study (30 seeds each, same 900-evaluation budget)
    # ------------------------------------------------------------------
    print("\n[Step 3] Running parameter study (GA p_mut sweep & ACO rho sweep, 30 seeds each)...")
    ga_sweep_rows = []
    for pm in pd_cfg.GA_PMUT_SWEEP:
        runs = [run_ga(s, p_mut=pm) for s in pd_cfg.SEEDS]
        row = summarize_runs(f"GA pm={pm:.4g}", runs, exact_opt_cost)
        row["param_name"] = "p_mut"
        row["param"] = pm
        ga_sweep_rows.append(row)
        print(f"  GA  p_mut={pm:<6.4g} | best={row['best']:10.2f} mean={row['mean']:10.2f} "
              f"std={row['std']:7.2f} | opt={row['opt_hit_count']:2d}/{pd_cfg.N_SEEDS} ({row['opt_hit_pct']:5.1f}%)")

    aco_sweep_rows = []
    for rho in pd_cfg.ACO_RHO_SWEEP:
        runs = [run_aco(s, rho=rho) for s in pd_cfg.SEEDS]
        row = summarize_runs(f"ACO rho={rho:.2f}", runs, exact_opt_cost)
        row["param_name"] = "rho"
        row["param"] = rho
        aco_sweep_rows.append(row)
        print(f"  ACO rho  ={rho:<6.2f} | best={row['best']:10.2f} mean={row['mean']:10.2f} "
              f"std={row['std']:7.2f} | opt={row['opt_hit_count']:2d}/{pd_cfg.N_SEEDS} ({row['opt_hit_pct']:5.1f}%)")

    write_csv(os.path.join(RESULTS_DIR, "param_study_ga.csv"), ga_sweep_rows)
    write_csv(os.path.join(RESULTS_DIR, "param_study_aco.csv"), aco_sweep_rows)

    # ------------------------------------------------------------------
    # 4. Penalty-Weight Sensitivity Study across (w_sw, w_duty) regimes
    # ------------------------------------------------------------------
    print("\n[Step 4] Running penalty-weight (w_sw, w_duty) sensitivity study (20 seeds/regime)...")
    sens_seeds = pd_cfg.SEEDS[:20]
    regime_rows = []
    for label, w_sw, w_duty in pd_cfg.PENALTY_REGIMES:
        ref = exact_16bit_grid_search(w_sw=w_sw, w_duty=w_duty)
        opt_c = ref["best_cost"]
        det = ref["best_details"]
        g_runs = [run_ga(s, w_sw=w_sw, w_duty=w_duty) for s in sens_seeds]
        a_runs = [run_aco(s, w_sw=w_sw, w_duty=w_duty) for s in sens_seeds]
        g_sum = summarize_runs("GA", g_runs, opt_c, w_sw=w_sw, w_duty=w_duty)
        a_sum = summarize_runs("ACO", a_runs, opt_c, w_sw=w_sw, w_duty=w_duty)
        row = {
            "regime": label,
            "w_sw": w_sw,
            "w_duty": w_duty,
            "exact_opt_J": opt_c,
            "opt_ints": str(ref["best_ints"]),
            "opt_bits": bits_to_str(ref["best_bits"]),
            "opt_monetary_cost": det["monetary_cost"],
            "opt_fuel_cost": det["fuel_cost"],
            "opt_startup_cost": det["startup_cost"],
            "opt_switches": det["total_switches"],
            "opt_duty_sq_err": det["duty_sq_err"],
            "ga_mean_J": g_sum["mean"],
            "ga_std_J": g_sum["std"],
            "ga_opt_hit_pct": g_sum["opt_hit_pct"],
            "aco_mean_J": a_sum["mean"],
            "aco_std_J": a_sum["std"],
            "aco_opt_hit_pct": a_sum["opt_hit_pct"],
        }
        regime_rows.append(row)
        print(
            f"  {label:<16} (w_sw={w_sw:4.0f}, w_duty={w_duty:6.0f}) | "
            f"q*={str(ref['best_ints']):<14} | Fuel+SU={det['monetary_cost']:9.1f} | "
            f"SW={det['total_switches']:2d} | DutySq={det['duty_sq_err']:.5f} | "
            f"GA hit={g_sum['opt_hit_pct']:5.1f}% vs ACO hit={a_sum['opt_hit_pct']:5.1f}%"
        )
    write_csv(os.path.join(RESULTS_DIR, "penalty_sensitivity.csv"), regime_rows)

    # ------------------------------------------------------------------
    # 5. Generate Best Schedule CSV + All 5 Figures + Summary JSON
    # ------------------------------------------------------------------
    print("\n[Step 5] Saving best 24-hour dispatch table and generating all 5 figures...")
    overall_best_run = min(ga_runs + aco_runs, key=lambda r: r["best_cost"])
    best_det = simulate_uc(overall_best_run["best_theta"], return_details=True)
    best_ok, best_audit = verify_schedule_constraints(best_det)
    assert best_ok, f"Best schedule failed hard constraint check: {best_audit}"

    # Export hourly dispatch schedule table to CSV
    sched_rows = []
    for t in range(pd_cfg.HOURS):
        row = {
            "hour": t + 1,
            "demand_mw": pd_cfg.DEMAND[t],
            "req_cap_mw": pd_cfg.REQ_CAP[t],
            "committed_cap_mw": best_det["hourly_cap"][t],
            "fuel_rm": round(best_det["hourly_fuel"][t], 2),
            "startup_rm": round(best_det["hourly_su"][t], 2),
        }
        for g in range(pd_cfg.N_GEN):
            row[f"G{g+1}_u"] = best_det["u_sched"][t][g]
            row[f"G{g+1}_mw"] = round(best_det["p_sched"][t][g], 2)
        sched_rows.append(row)
    write_csv(os.path.join(RESULTS_DIR, "best_schedule_24h.csv"), sched_rows)

    plot_convergence(
        evals, ga_runs, aco_runs, rand_runs,
        def_res["best_cost"], exact_opt_cost,
        os.path.join(RESULTS_DIR, "fig1_convergence.png"),
    )
    plot_parameter_study(
        ga_sweep_rows, aco_sweep_rows, exact_opt_cost,
        os.path.join(RESULTS_DIR, "fig2_parameter_study.png"),
    )
    plot_best_schedule(
        best_det,
        f"J={best_det['total_cost']:,.2f} RM, q={decode_bits_to_ints(overall_best_run['best_bits'])}",
        os.path.join(RESULTS_DIR, "fig3_best_schedule.png"),
    )
    plot_penalty_sensitivity(
        regime_rows,
        os.path.join(RESULTS_DIR, "fig4_penalty_sensitivity.png"),
    )
    plot_bit_diagnostics(
        ga_runs, aco_runs, grid_ref["global_opt_bit_freq"],
        grid_ref["n_global_opt_states"],
        os.path.join(RESULTS_DIR, "fig5_bit_diagnostics.png"),
    )

    summary_payload = {
        "config": {
            "n_gen": pd_cfg.N_GEN,
            "hours": pd_cfg.HOURS,
            "n_bits": pd_cfg.N_BITS,
            "pop_size": pd_cfg.POP_SIZE,
            "n_iters": pd_cfg.N_ITERS,
            "eval_budget": pd_cfg.EVAL_BUDGET,
            "seeds": pd_cfg.SEEDS,
            "w_sw": pd_cfg.DEFAULT_W_SW,
            "w_duty": pd_cfg.DEFAULT_W_DUTY,
            "w_def": pd_cfg.DEFAULT_W_DEFICIT,
            "r_target": pd_cfg.R_TARGET,
        },
        "landscape_audit": {
            "exact_opt_cost": exact_opt_cost,
            "best_ints": list(grid_ref["best_ints"]),
            "best_bits": bits_to_str(grid_ref["best_bits"]),
            "best_theta": [round(x, 6) for x in grid_ref["best_theta"]],
            "feasible_count": grid_ref["feasible_count"],
            "feasible_pct": grid_ref["feasible_pct"],
            "n_global_opt_states": grid_ref["n_global_opt_states"],
            "global_opt_pct": grid_ref["global_opt_pct"],
            "n_local_optima": grid_ref["n_local_optima"],
            "unique_cost_levels": grid_ref["unique_cost_levels"],
            "merit_vs_lambda_ed_gap_rm": ed_gap_rm,
            "merit_vs_lambda_ed_gap_pct": ed_gap_pct,
        },
        "main_comparison": main_rows,
        "wilcoxon_tests": stat_tests,
        "ga_param_study": ga_sweep_rows,
        "aco_param_study": aco_sweep_rows,
        "penalty_sensitivity": regime_rows,
        "best_schedule_audit": {
            "all_hard_constraints_ok": best_ok,
            "audit": best_audit,
            "monetary_cost": best_det["monetary_cost"],
            "fuel_cost": best_det["fuel_cost"],
            "startup_cost": best_det["startup_cost"],
            "total_switches": best_det["total_switches"],
            "duty_sq_err": best_det["duty_sq_err"],
            "r_final": [round(x, 4) for x in best_det["r_final"]],
        },
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nAll results and 5 figures saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo_mode(seed=42)
    else:
        run_full_experiments()
