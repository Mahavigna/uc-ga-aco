"""
sweep.py — Experimental Sweeps, Manual Baselines, Multi-Core Pool & CSV Export (Plain C-Style Python)
Provides 4 public functions called by main.py:
  - print_grid_audit(grid)
  - run_scenario_sweep(grid)
  - run_multi_seed(grid, seeds)
  - run_param_sweeps(grid, seeds, default_cache=None)

Imports ONLY uc_model.py and algorithms.py (zero nested functions, zero lambdas, zero comprehensions).
"""

import concurrent.futures
import csv
import math
import os
import time

from algorithms import (
    ACO_ELITE_TOP,
    ACO_RHO,
    ACO_RHO_SWEEP,
    EPOCHS,
    EVAL_BUDGET,
    GA_KEEP_TOP,
    GA_KILL_FRAC,
    GA_PMUT,
    GA_PMUT_SWEEP,
    POP_SIZE,
    run_aco,
    run_ga,
    run_random,
)
from model_gso import (
    COAL_PRICE_RM_PER_MMBTU,
    GAS_TIER1_PRICE_RM_PER_MMBTU,
    GAS_TIER2_PRICE_RM_PER_MMBTU,
    RP4_BASE_GENERATION_RM_PER_MWH,
    actual_gso_operating_cost_rm,
)
from uc_model import (
    BASE_DIRECTORY,
    FOUR_BIT_MASK,
    HOURS_PER_DAY,
    SPINNING_RESERVE_FRACTION,
    cut_in_thresholds_from_fractions,
    cut_in_thresholds_from_integers,
    evaluate_all_days_rm,
    evaluate_fraction_thresholds_rm,
    evaluate_integer_chromosome_rm,
    format_binary_chromosome,
    simulate_day,
)

# ===========================================================================
# Cross-OS Process Pool Configuration (Linux / Windows / macOS)
# Windows WaitForMultipleObjects caps ProcessPoolExecutor at 61 workers.
# ===========================================================================
CPU_COUNT = os.cpu_count()
if CPU_COUNT is None or CPU_COUNT < 1:
    CPU_COUNT = 1

if os.name == "nt":
    MAX_WORKERS = min(CPU_COUNT, 61)
else:
    MAX_WORKERS = CPU_COUNT

WORKER_GRID = None


def init_worker(grid):
    """Receive GridModel ONCE per worker process (safe on Linux fork & Windows/macOS spawn)."""
    global WORKER_GRID
    WORKER_GRID = grid


def execute_worker_job(job_tuple):
    """Top-level picklable worker for Random, GA, and ACO (including parameter sweeps)."""
    algorithm_name = job_tuple[0]
    seed = job_tuple[1]
    parameter_value = job_tuple[2]

    if algorithm_name == "random":
        result = run_random(seed, WORKER_GRID)
    elif algorithm_name == "ga":
        result = run_ga(seed, WORKER_GRID, p_mut=parameter_value)
    else:
        result = run_aco(seed, WORKER_GRID, rho=parameter_value)

    return (algorithm_name, seed, parameter_value, result)


# ===========================================================================
# Plain C-Style Statistics & CSV Helpers
# ===========================================================================
def compute_mean_and_std(values):
    """Return (mean, sample_std) with ddof=1 when len(values) > 1, else std = 0.0."""
    count = len(values)
    total = 0.0
    for value in values:
        total += float(value)
    mean_value = total / float(count)

    if count <= 1:
        return mean_value, 0.0

    squared_diff_sum = 0.0
    for value in values:
        diff = float(value) - mean_value
        squared_diff_sum += diff * diff
    std_value = math.sqrt(squared_diff_sum / float(count - 1))
    return mean_value, std_value


def compute_summary_stats(values):
    """Return (best_min, mean, sample_std, worst_max) for a non-empty list of costs."""
    min_value = float(values[0])
    max_value = float(values[0])
    for value in values:
        val = float(value)
        if val < min_value:
            min_value = val
        if val > max_value:
            max_value = val
    mean_value, std_value = compute_mean_and_std(values)
    return min_value, mean_value, std_value, max_value


def write_dict_rows_csv(file_path, rows):
    """Write a list of uniform dictionaries to CSV using the keys of the first row."""
    fieldnames = list(rows[0].keys())
    with open(file_path, "w", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def get_display_scaling(grid):
    """Return (cost_divisor, unit_label, multi_seed_format, scenario_format)."""
    if grid.has_real_gso_data:
        return 1.0e6, "M RM", "10.3f", ".2f"
    return 1.0, "RM", "11,.1f", ",.2f"


def get_manual_baseline(grid):
    """Build the human engineering merit-order baseline dynamically for either mode."""
    if grid.mode == "kazarlis":
        q_vector = (0, 0, 9, 9, 10, 12, 13, 14, 14, 15)
        b_vector = (0.00, 0.00, 0.60, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)
        return "Manual Guess 1", q_vector, b_vector

    # Dynamic merit ramp by Malaysian technology class (adapts automatically to CSV row count)
    class_ramps = {
        "Coal-USC": [0],
        "Coal-Sub": [0],
        "CCGT-New": [0, 0, 0, 0, 4, 5],
        "CCGT-Mid": [5, 7, 8, 9, 10],
        "Hydro":    [10, 11, 12, 12, 13, 13, 14],
        "CCGT-Old": [15],
        "Gas-Conv": [15],
        "Gas-OCGT": [15],
    }
    class_counts = {}
    q_list = []
    b_list = []
    for generator in grid.generators:
        gen_class = generator.generator_class
        if gen_class not in class_counts:
            class_counts[gen_class] = 0
        ramp = class_ramps[gen_class]
        ramp_index = class_counts[gen_class]
        if ramp_index >= len(ramp):
            ramp_index = len(ramp) - 1
        q_val = ramp[ramp_index]
        q_list.append(q_val)
        b_list.append(float(q_val) / float(FOUR_BIT_MASK))
        class_counts[gen_class] += 1

    return "Manual Merit", tuple(q_list), tuple(b_list)


# ===========================================================================
# 1. Grid & Equation Audit
# ===========================================================================
def print_grid_audit(grid):
    """Print fleet specs, measured power-system factors, and exact 2-level equations."""
    stats = grid.grid_statistics
    print("=" * 106)
    print(f"MODE = '{grid.mode.upper()}' | {grid.title}")
    print("=" * 106)
    if grid.mode == "kazarlis":
        sector_sum = sum(stats["sector_peak_demand_mw"].values())
        print("  Sources: Kazarlis et al. (1996) [Vaisakh 2011 Table 2; Sarjiya 2015 Tables II-III] + Malaysian ST/TNB O&M proxies")
        print(f"  District X Sub-Sectors : {stats['sector_peak_demand_mw']} (Sum = {sector_sum:.0f} MW)")
        print(f"  Peak Load: {stats['peak_demand_mw']:.1f} MW | Avg: {stats['average_demand_mw']:.2f} MW | Installed Cap: {grid.total_dispatchable_mw:.1f} MW ({grid.num_generators} units)")
        print(f"  Diversity (DF): {stats['diversity_factor']:.3f} | Load Factor (LF): {100.0*stats['load_factor']:.2f}% | Utilization (UF): {100.0*stats['utilization_factor']:.2f}%")
    else:
        print("  Real CSV Inputs (Malaysia Only):")
        print("    1. gso_power_stations_taac2024.csv               (https://www.gso.org.my/SystemData/PowerStation.aspx)")
        print("    2. SystemDemand(01-Nov-2026_to_01-Dec-2026).csv  (https://www.gso.org.my/SystemData/SystemDemand.aspx)")
        print("    3. gso_currentgen_1month.csv                     (https://www.gso.org.my/SystemData/CurrentGen.aspx)")
        print(f"  RP4 Tariffs (Single Buyer/ST): Coal ACP=RM {COAL_PRICE_RM_PER_MMBTU:.2f}/mmBTU | Gas T1=RM {GAS_TIER1_PRICE_RM_PER_MMBTU:.2f} | Gas T2=RM {GAS_TIER2_PRICE_RM_PER_MMBTU:.2f} | Base={RP4_BASE_GENERATION_RM_PER_MWH:.2f} RM/MWh")
        print(f"  Fleet      : {grid.num_generators} dispatchable = {grid.total_dispatchable_mw:,.2f} MW (+ {grid.solar_station_count} Solar = {grid.solar_capacity_mw:,.2f} MW)")
        print(f"  31-Day Load: Peak {stats['peak_demand_mw']:,.1f} MW ({grid.peak_day}) | Min {stats['min_demand_mw']:,.1f} MW | Avg {stats['average_demand_mw']:,.1f} MW")
        print(f"  Factors    : DF = {stats['diversity_factor']:.3f} | Monthly LF = {100.0*stats['load_factor']:.2f}% (Peak-Day {100.0*stats['peak_day_load_factor']:.2f}%) | UF = {100.0*stats['utilization_factor']:.2f}% | ResMargin = {100.0*stats['reserve_margin']:.2f}%")

    print(f"\n=== {grid.num_generators}-UNIT FLEET & RM COST RATES ===")
    print(f"{'ID':>3s} {'Station':30s} {'Class':9s} {'Pmin':>6s} {'Pmax':>7s} {'a(RM/h)':>8s} {'b(RM/MWh)':>9s} {'VOM':>5s} {'Lab/h':>7s} {'SU(RM)':>9s}")
    print("-" * 106)
    for index in range(grid.num_generators):
        generator = grid.generators[index]
        print(
            f"G{index+1:02d} {generator.station_name[:30]:30s} {generator.generator_class:9s} "
            f"{generator.min_power_mw:6.1f} {generator.max_power_mw:7.1f} "
            f"{generator.fuel_no_load_rm_per_hour:8.0f} {generator.fuel_linear_rm_per_mwh:9.2f} "
            f"{generator.variable_maintenance_rm_per_mwh:5.1f} {generator.labour_cost_rm_per_hour:7.0f} "
            f"{generator.startup_cost_rm:9.0f}"
        )

    total_bits = grid.total_chromosome_bits
    if grid.hydro_daily_cap_mwh is not None:
        hydro_penalty_str = f" + {grid.penalty_hydro_excess_rm_per_mwh:,.0f}*max(0, E_hydro-{grid.hydro_daily_cap_mwh:,.0f})"
    else:
        hydro_penalty_str = ""

    print("\n=== EXPLICIT 2-LEVEL HEAVISIDE UNIT-STEP EQUATIONS ===")
    print(f"  Encoding ({total_bits}-bit, 2^{total_bits}={2**total_bits:.2e}): direct 4-bit int q_i in 0b0000..0b1111 (0..15), b_i = q_i/15")
    print(f"    D_cut,i = {grid.cut_in_base_mw:,.0f} + {grid.cut_in_span_mw:,.0f}*b_i = {grid.cut_in_base_mw:,.0f} + {grid.cut_in_step_mw:.0f}*q_i [MW]")
    print("  Level 1: u_i(t) = u(D_net(t) - D_cut,i),  G_i(t) = u_i(t)*[P_min,i + alpha(t)*(P_max,i - P_min,i)],  S(b,t) = sum G_i(t)")
    print(
        f"  Level 2: C_RM(b) = sum[Fuel + SU + VOM*G + Lab*u] + {grid.penalty_blackout_rm_per_mwh:,.0f}*Unmet"
        f" + {grid.penalty_reserve_deficit_rm_per_mwh:,.0f}*ResDef + {grid.penalty_wasted_capacity_rm_per_mwh:,.0f}*Waste"
        f" + {grid.penalty_overgeneration_rm_per_mwh:,.0f}*Spill{hydro_penalty_str}"
    )


# ===========================================================================
# 2. Manual Scenario Sweep (No Optimizer)
# ===========================================================================
def run_scenario_sweep(grid):
    """Manual threshold sweeps (no optimizer) -> {file_prefix}scenarios.csv."""
    num_generators = grid.num_generators
    cost_divisor, unit_label, _, scenario_fmt = get_display_scaling(grid)
    manual_label, _, manual_b_vector = get_manual_baseline(grid)

    if grid.mode == "kazarlis":
        scenarios = [
            ("All always ON (b=0.0)",   (0.0,) * num_generators),
            ("All mid cut-in (b=0.5)",  (0.5,) * num_generators),
            ("All high cut-in (b=0.8)", (0.8,) * num_generators),
            ("Base+Mid+Peak guess 1",   manual_b_vector),
            ("Base+Mid+Peak guess 2",   (0.00, 0.00, 0.53, 0.60, 0.67, 0.80, 0.87, 0.87, 0.93, 1.00)),
            ("Cheaper-first ramp",      (0.00, 0.00, 0.53, 0.53, 0.73, 0.80, 0.93, 0.87, 0.93, 1.00)),
            ("Only Base ON (blackout)", (0.00, 0.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)),
        ]
    else:
        coal_only_b = []
        coal_and_hydro_b = []
        for generator in grid.generators:
            if generator.fuel_type == "Coal":
                coal_only_b.append(0.0)
                coal_and_hydro_b.append(0.0)
            elif generator.fuel_type == "Water":
                coal_only_b.append(1.0)
                coal_and_hydro_b.append(0.0)
            else:
                coal_only_b.append(1.0)
                coal_and_hydro_b.append(1.0)

        scenarios = [
            ("All-ON (q=0, 12.6 GW)",          (0.0,) * num_generators),
            ("All Mid Cut-In (q=7, 16.8 GW)",  (7.0 / 15.0,) * num_generators),
            ("All High Cut-In (q=12, 19.8 GW)",(12.0 / 15.0,) * num_generators),
            ("Coal-Only (Blackout)",           tuple(coal_only_b)),
            ("Coal+Hydro Only (Blackout)",     tuple(coal_and_hydro_b)),
            (f"{manual_label} (dynamic)",      manual_b_vector),
        ]

    print(f"\n=== MANUAL SCENARIO SWEEP (NO OPTIMIZER — {unit_label}/DAY) ===")
    print(f"{'Scenario':32s} | {'Train':>11s} | {'Fuel':>9s} {'Maint':>9s} {'Lab':>8s} {'SU':>8s} | {'UpHrs':>5s} {'Waste':>8s} {'Unmet':>7s} {'ResDef':>7s} | {'PeakTotal':>12s}")
    print("-" * 126)

    scenario_rows = []
    for scenario_name, b_vector in scenarios:
        cut_in_mw = cut_in_thresholds_from_fractions(b_vector, grid)
        train_cost_rm = evaluate_fraction_thresholds_rm(b_vector, grid)
        peak_result = simulate_day(cut_in_mw, grid, day=grid.peak_day, return_full_breakdown=True)
        all_days_result = evaluate_all_days_rm(cut_in_mw, grid)

        print(
            f"{scenario_name:32s} | {format(train_cost_rm / cost_divisor, scenario_fmt):>11s} | "
            f"{peak_result['fuel_rm'] / cost_divisor:9.2f} {peak_result['maintenance_rm'] / cost_divisor:9.2f} "
            f"{peak_result['labour_rm'] / cost_divisor:8.2f} {peak_result['startup_rm'] / cost_divisor:8.2f} | "
            f"{peak_result['total_uptime_hours']:5d} {peak_result['wasted_capacity_mwh']:8.0f} "
            f"{peak_result['unmet_demand_mwh']:7.0f} {peak_result['reserve_deficit_mwh']:7.0f} | "
            f"{format(peak_result['total_rm'] / cost_divisor, scenario_fmt):>12s}"
        )
        scenario_rows.append({
            "scenario": scenario_name,
            "train_rm_day": round(train_cost_rm, 2),
            "peak_operating_rm": round(peak_result["operating_rm"], 2),
            "peak_total_rm": round(peak_result["total_rm"], 2),
            "peak_fuel_rm": round(peak_result["fuel_rm"], 2),
            "peak_maint_rm": round(peak_result["maintenance_rm"], 2),
            "peak_labour_rm": round(peak_result["labour_rm"], 2),
            "peak_startup_rm": round(peak_result["startup_rm"], 2),
            "peak_penalty_rm": round(peak_result["penalty_rm"], 2),
            "peak_unmet_mwh": round(peak_result["unmet_demand_mwh"], 2),
            "peak_res_def_mwh": round(peak_result["reserve_deficit_mwh"], 2),
            "peak_waste_cap_mwh": round(peak_result["wasted_capacity_mwh"], 2),
            "peak_hydro_mwh": round(peak_result["hydro_energy_mwh"], 2),
            "month31_mean_total_rm": round(all_days_result["mean_total_rm"], 2),
            "month31_zero_blackout_days": all_days_result["zero_blackout_days"],
        })

    output_csv_path = os.path.join(BASE_DIRECTORY, f"{grid.file_prefix}scenarios.csv")
    write_dict_rows_csv(output_csv_path, scenario_rows)
    print(f"Saved -> {output_csv_path}")
    return scenario_rows


# ===========================================================================
# 3. Multi-Seed Benchmark (Random vs. GA vs. ACO)
# ===========================================================================
def run_multi_seed(grid, seeds):
    """Run Random, GA, and ACO across `seeds` and write per-seed, convergence, and Best-of-N CSVs."""
    num_generators = grid.num_generators
    num_seeds = len(seeds)
    cost_divisor, unit_label, num_fmt, _ = get_display_scaling(grid)

    manual_label, manual_q_tuple, manual_b_vector = get_manual_baseline(grid)
    all_on_q = [0] * num_generators
    manual_q = list(manual_q_tuple)
    all_on_train_rm = evaluate_integer_chromosome_rm(all_on_q, grid)
    manual_train_rm = evaluate_fraction_thresholds_rm(manual_b_vector, grid)

    workers = min(MAX_WORKERS, 3 * num_seeds)
    print(
        f"\n=== MULTI-SEED BENCHMARK ({grid.mode.upper()} | n={num_seeds} seeds | "
        f"POP={POP_SIZE} x EPOCHS={EPOCHS} = {EVAL_BUDGET:,} evals | "
        f"GA Kill={100.0*GA_KILL_FRAC:.0f}% (Keep {GA_KEEP_TOP}) | ACO Elite={ACO_ELITE_TOP} | "
        f"Workers={workers}/{CPU_COUNT} cores) ==="
    )
    print(
        f"  Baselines ({unit_label}/d): All-ON = {format(all_on_train_rm / cost_divisor, num_fmt).strip()} | "
        f"{manual_label} = {format(manual_train_rm / cost_divisor, num_fmt).strip()}"
    )
    print(f"{'Seed':>4s} | {'Random':>12s} {'Time':>6s} | {'GA':>12s} {'Time':>6s} | {'ACO':>12s} {'Time':>6s} | {'Winner':>6s}")
    print("-" * 80)

    random_costs = []
    ga_costs = []
    aco_costs = []
    random_times = []
    ga_times = []
    aco_times = []
    random_histories = []
    ga_histories = []
    aco_histories = []

    best_random_cost = float("inf")
    best_random_q = None
    best_random_seed = -1

    best_ga_cost = float("inf")
    best_ga_q = None
    best_ga_seed = -1

    best_aco_cost = float("inf")
    best_aco_q = None
    best_aco_seed = -1

    per_seed_rows = []

    # Build ordered job list: (random, ga, aco) for each seed
    jobs = []
    for seed in seeds:
        jobs.append(("random", seed, None))
        jobs.append(("ga", seed, None))
        jobs.append(("aco", seed, None))

    wall_start = time.perf_counter()
    pool = None
    if workers > 1:
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=init_worker,
            initargs=(grid,),
        )
        result_iterator = pool.map(execute_worker_job, jobs)
    else:
        init_worker(grid)
        result_iterator = None

    seed_bucket = {}
    try:
        for job_index in range(len(jobs)):
            if result_iterator is not None:
                job_result = next(result_iterator)
            else:
                job_result = execute_worker_job(jobs[job_index])

            algorithm_name = job_result[0]
            seed = job_result[1]
            algo_output = job_result[3]
            seed_bucket[algorithm_name] = algo_output

            if len(seed_bucket) == 3:
                random_q, random_cost, random_hist, random_time = seed_bucket["random"]
                ga_q, ga_cost, ga_hist, ga_time = seed_bucket["ga"]
                aco_q, aco_cost, aco_hist, aco_time = seed_bucket["aco"]
                seed_bucket.clear()

                random_costs.append(random_cost)
                random_times.append(random_time)
                random_histories.append(random_hist)

                ga_costs.append(ga_cost)
                ga_times.append(ga_time)
                ga_histories.append(ga_hist)

                aco_costs.append(aco_cost)
                aco_times.append(aco_time)
                aco_histories.append(aco_hist)

                if random_cost < best_random_cost:
                    best_random_cost = random_cost
                    best_random_q = list(random_q)
                    best_random_seed = seed
                if ga_cost < best_ga_cost:
                    best_ga_cost = ga_cost
                    best_ga_q = list(ga_q)
                    best_ga_seed = seed
                if aco_cost < best_aco_cost:
                    best_aco_cost = aco_cost
                    best_aco_q = list(aco_q)
                    best_aco_seed = seed

                if ga_cost < aco_cost:
                    winner = "GA"
                elif aco_cost < ga_cost:
                    winner = "ACO"
                else:
                    winner = "TIE"

                print(
                    f"{seed:4d} | {format(random_cost / cost_divisor, num_fmt):>12s} {random_time:5.2f}s | "
                    f"{format(ga_cost / cost_divisor, num_fmt):>12s} {ga_time:5.2f}s | "
                    f"{format(aco_cost / cost_divisor, num_fmt):>12s} {aco_time:5.2f}s | {winner:>6s}",
                    flush=True,
                )
                per_seed_rows.append({
                    "seed": seed,
                    "random_rm": round(random_cost, 2),
                    "random_time_s": round(random_time, 5),
                    "ga_rm": round(ga_cost, 2),
                    "ga_time_s": round(ga_time, 5),
                    "aco_rm": round(aco_cost, 2),
                    "aco_time_s": round(aco_time, 5),
                    "winner_ga_vs_aco": winner,
                })
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    wall_elapsed = time.perf_counter() - wall_start

    ga_wins = 0
    aco_wins = 0
    for idx in range(num_seeds):
        if ga_costs[idx] < aco_costs[idx]:
            ga_wins += 1
        elif aco_costs[idx] < ga_costs[idx]:
            aco_wins += 1

    print(f"\n=== AGGREGATE STATS ({num_seeds} SEEDS | {unit_label}/DAY | Wall {wall_elapsed:.2f}s on {workers} cores) ===")
    summary_groups = [
        ("Random", random_costs, random_times),
        (f"GA (p_mut={GA_PMUT[grid.mode]})", ga_costs, ga_times),
        (f"ACO (rho={ACO_RHO[grid.mode]})", aco_costs, aco_times),
    ]
    for label, cost_list, time_list in summary_groups:
        best_val, mean_val, std_val, worst_val = compute_summary_stats(cost_list)
        mean_time, _ = compute_mean_and_std(time_list)
        pct_vs_all_on = 100.0 * (mean_val - all_on_train_rm) / all_on_train_rm
        print(
            f"  {label:18s} | Best={format(best_val / cost_divisor, num_fmt).strip():>10s}  "
            f"Mean={format(mean_val / cost_divisor, num_fmt).strip():>10s}  "
            f"Std={format(std_val / cost_divisor, num_fmt).strip():>8s}  "
            f"Worst={format(worst_val / cost_divisor, num_fmt).strip():>10s} | "
            f"{mean_time:.3f}s ({pct_vs_all_on:+.1f}% vs All-ON)"
        )
    print(f"  Head-to-Head: GA wins = {ga_wins}/{num_seeds} | ACO wins = {aco_wins}/{num_seeds}")

    # Evaluate Best-of-N solutions on peak day and across all calendar days
    best_methods = [
        ("All-ON",     all_on_q,      cut_in_thresholds_from_integers(all_on_q, grid),      -1),
        (manual_label, manual_q,      cut_in_thresholds_from_fractions(manual_b_vector, grid), -1),
        ("Random",     best_random_q, cut_in_thresholds_from_integers(best_random_q, grid), best_random_seed),
        ("GA",         best_ga_q,     cut_in_thresholds_from_integers(best_ga_q, grid),     best_ga_seed),
        ("ACO",        best_aco_q,    cut_in_thresholds_from_integers(best_aco_q, grid),    best_aco_seed),
    ]

    peak_results_by_method = {}
    all_days_by_method = {}
    best_summary_rows = []

    for method_name, q_vector, cut_in_mw, winning_seed in best_methods:
        train_sum = 0.0
        for train_day in grid.training_days:
            train_sum += simulate_day(cut_in_mw, grid, day=train_day)
        train_cost_rm = train_sum / float(len(grid.training_days))

        peak_result = simulate_day(cut_in_mw, grid, day=grid.peak_day, return_full_breakdown=True)
        all_days_result = evaluate_all_days_rm(cut_in_mw, grid)
        peak_results_by_method[method_name] = peak_result
        all_days_by_method[method_name] = all_days_result

        row = {
            "method": method_name,
            "best_seed": winning_seed,
            "train_rm_day": round(train_cost_rm, 2),
            "peak_operating_rm": round(peak_result["operating_rm"], 2),
            "peak_total_rm": round(peak_result["total_rm"], 2),
            "peak_fuel_rm": round(peak_result["fuel_rm"], 2),
            "peak_maint_rm": round(peak_result["maintenance_rm"], 2),
            "peak_labour_rm": round(peak_result["labour_rm"], 2),
            "peak_startup_rm": round(peak_result["startup_rm"], 2),
            "peak_penalty_rm": round(peak_result["penalty_rm"], 2),
            "peak_waste_mwh": round(peak_result["wasted_capacity_mwh"], 2),
            "peak_unmet_mwh": round(peak_result["unmet_demand_mwh"], 2),
            "peak_res_def_mwh": round(peak_result["reserve_deficit_mwh"], 2),
            "peak_coal_mwh": round(peak_result["coal_energy_mwh"], 2),
            "peak_gas_mwh": round(peak_result["gas_energy_mwh"], 2),
            "peak_hydro_mwh": round(peak_result["hydro_energy_mwh"], 2),
            "peak_solar_mwh": round(peak_result["solar_energy_mwh"], 2),
            "peak_uptime_h": peak_result["total_uptime_hours"],
            "month31_mean_total_rm": round(all_days_result["mean_total_rm"], 2),
            "month31_mean_op_rm": round(all_days_result["mean_operating_rm"], 2),
            "month31_zero_blackout_days": all_days_result["zero_blackout_days"],
            "month31_strict_feas_days": all_days_result["strict_feasible_days"],
            "bits_str": format_binary_chromosome(q_vector),
        }
        for i in range(num_generators):
            row[f"bin{i+1}"] = f"{q_vector[i]:04b}"
            row[f"q{i+1}"] = q_vector[i]
            row[f"b{i+1}"] = round((cut_in_mw[i] - grid.cut_in_base_mw) / grid.cut_in_span_mw, 4)
            row[f"dcut{i+1}"] = round(cut_in_mw[i], 1)
            row[f"up{i+1}"] = peak_result["generator_uptime_hours"][i]
        best_summary_rows.append(row)

    # Export all multi-seed CSV files
    prefix = grid.file_prefix
    per_seed_csv_path = os.path.join(BASE_DIRECTORY, f"{prefix}per_seed.csv")
    convergence_csv_path = os.path.join(BASE_DIRECTORY, f"{prefix}convergence.csv")
    best_summary_csv_path = os.path.join(BASE_DIRECTORY, f"{prefix}best_summary.csv")
    schedule_24h_csv_path = os.path.join(BASE_DIRECTORY, f"{prefix}best_schedule_24h.csv")
    validation_31d_csv_path = os.path.join(BASE_DIRECTORY, f"{prefix}best_31days.csv")

    write_dict_rows_csv(per_seed_csv_path, per_seed_rows)

    with open(convergence_csv_path, "w", newline="") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow([
            "epoch", "evals",
            "random_mean_rm", "random_std_rm",
            "ga_mean_rm", "ga_std_rm",
            "aco_mean_rm", "aco_std_rm",
        ])
        for epoch_index in range(EPOCHS):
            random_epoch_vals = []
            ga_epoch_vals = []
            aco_epoch_vals = []
            for seed_index in range(num_seeds):
                random_epoch_vals.append(random_histories[seed_index][epoch_index])
                ga_epoch_vals.append(ga_histories[seed_index][epoch_index])
                aco_epoch_vals.append(aco_histories[seed_index][epoch_index])

            r_mean, r_std = compute_mean_and_std(random_epoch_vals)
            g_mean, g_std = compute_mean_and_std(ga_epoch_vals)
            a_mean, a_std = compute_mean_and_std(aco_epoch_vals)
            writer.writerow([
                epoch_index + 1,
                (epoch_index + 1) * POP_SIZE,
                round(r_mean, 2), round(r_std, 2),
                round(g_mean, 2), round(g_std, 2),
                round(a_mean, 2), round(a_std, 2),
            ])

    write_dict_rows_csv(best_summary_csv_path, best_summary_rows)

    # Export peak-day 24-hour dispatch table
    peak_profile = grid.day_profiles[grid.peak_day]
    hourly_fieldnames = [
        "hour", "demand_mw", "solar_mw", "net_demand_mw", "req_cap_110_mw",
        "gso_coal_mw", "gso_gas_mw", "gso_hydro_mw",
        "allon_cap_mw", "manual_cap_mw",
        "ga_cap_mw", "ga_supply_mw", "ga_coal_mw", "ga_gas_mw", "ga_hydro_mw",
        "aco_cap_mw", "aco_supply_mw", "aco_coal_mw", "aco_gas_mw", "aco_hydro_mw",
    ]
    for i in range(num_generators):
        hourly_fieldnames.append(f"ga_g{i+1}")
    for i in range(num_generators):
        hourly_fieldnames.append(f"aco_g{i+1}")

    all_on_peak = peak_results_by_method["All-ON"]
    manual_peak = peak_results_by_method[manual_label]
    ga_peak = peak_results_by_method["GA"]
    aco_peak = peak_results_by_method["ACO"]

    with open(schedule_24h_csv_path, "w", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=hourly_fieldnames)
        writer.writeheader()
        for hour in range(HOURS_PER_DAY):
            row = {
                "hour": hour,
                "demand_mw": round(peak_profile.gross_demand_mw[hour], 2),
                "solar_mw": round(peak_profile.solar_generation_mw[hour], 2),
                "net_demand_mw": round(peak_profile.net_demand_mw[hour], 2),
                "req_cap_110_mw": round((1.0 + SPINNING_RESERVE_FRACTION) * peak_profile.net_demand_mw[hour], 2),
                "gso_coal_mw": round(peak_profile.actual_coal_mw[hour], 2),
                "gso_gas_mw": round(peak_profile.actual_gas_mw[hour], 2),
                "gso_hydro_mw": round(peak_profile.actual_hydro_mw[hour], 2),
                "allon_cap_mw": round(all_on_peak["hourly_online_capacity_mw"][hour], 2),
                "manual_cap_mw": round(manual_peak["hourly_online_capacity_mw"][hour], 2),
                "ga_cap_mw": round(ga_peak["hourly_online_capacity_mw"][hour], 2),
                "ga_supply_mw": round(ga_peak["hourly_supply_mw"][hour], 2),
                "ga_coal_mw": round(ga_peak["hourly_coal_mw"][hour], 2),
                "ga_gas_mw": round(ga_peak["hourly_gas_mw"][hour], 2),
                "ga_hydro_mw": round(ga_peak["hourly_hydro_mw"][hour], 2),
                "aco_cap_mw": round(aco_peak["hourly_online_capacity_mw"][hour], 2),
                "aco_supply_mw": round(aco_peak["hourly_supply_mw"][hour], 2),
                "aco_coal_mw": round(aco_peak["hourly_coal_mw"][hour], 2),
                "aco_gas_mw": round(aco_peak["hourly_gas_mw"][hour], 2),
                "aco_hydro_mw": round(aco_peak["hourly_hydro_mw"][hour], 2),
            }
            for i in range(num_generators):
                row[f"ga_g{i+1}"] = round(ga_peak["dispatch_matrix"][hour][i], 2)
                row[f"aco_g{i+1}"] = round(aco_peak["dispatch_matrix"][hour][i], 2)
            writer.writerow(row)

    print(
        f"Saved -> {per_seed_csv_path}\n"
        f"Saved -> {convergence_csv_path}\n"
        f"Saved -> {best_summary_csv_path}\n"
        f"Saved -> {schedule_24h_csv_path}"
    )

    # Export 31-day calendar validation table (GSO mode only)
    if grid.has_real_gso_data:
        with open(validation_31d_csv_path, "w", newline="") as file_handle:
            writer = csv.writer(file_handle)
            writer.writerow([
                "day", "is_train_day", "peak_demand_mw", "peak_net_mw",
                "gso_est_op_rm", "allon_total_rm", "manual_total_rm",
                "ga_total_rm", "ga_op_rm", "ga_unmet_mwh",
                "aco_total_rm", "aco_op_rm", "aco_unmet_mwh",
            ])
            for day_index in range(len(grid.all_days)):
                day_label = grid.all_days[day_index]
                day_profile = grid.day_profiles[day_label]
                gso_day_actual = actual_gso_operating_cost_rm(grid, day_label)
                all_on_day = all_days_by_method["All-ON"]["per_day"][day_index]
                manual_day = all_days_by_method[manual_label]["per_day"][day_index]
                ga_day = all_days_by_method["GA"]["per_day"][day_index]
                aco_day = all_days_by_method["ACO"]["per_day"][day_index]

                if day_label in grid.training_days:
                    is_train_flag = 1
                else:
                    is_train_flag = 0

                writer.writerow([
                    day_label,
                    is_train_flag,
                    round(max(day_profile.gross_demand_mw), 1),
                    round(max(day_profile.net_demand_mw), 1),
                    round(gso_day_actual["operating_rm"], 2),
                    round(all_on_day["total_rm"], 2),
                    round(manual_day["total_rm"], 2),
                    round(ga_day["total_rm"], 2),
                    round(ga_day["operating_rm"], 2),
                    round(ga_day["unmet_demand_mwh"], 2),
                    round(aco_day["total_rm"], 2),
                    round(aco_day["operating_rm"], 2),
                    round(aco_day["unmet_demand_mwh"], 2),
                ])
        print(f"Saved -> {validation_31d_csv_path}")

    return {
        "ga_costs": ga_costs,
        "ga_times": ga_times,
        "aco_costs": aco_costs,
        "aco_times": aco_times,
    }


# ===========================================================================
# 4. Parameter Sensitivity Sweeps (GA p_mut & ACO rho)
# ===========================================================================
def record_sweep_result(job_result, ga_results_map, aco_results_map, completed_count, total_jobs, wall_start):
    """Store one completed parameter-sweep job and print a single-line live progress counter."""
    algorithm_name = job_result[0]
    parameter_value = job_result[2]
    algo_output = job_result[3]
    cost = algo_output[1]
    elapsed_time = algo_output[3]

    if algorithm_name == "ga":
        target_map = ga_results_map
    else:
        target_map = aco_results_map

    if parameter_value not in target_map:
        target_map[parameter_value] = ([], [])
    target_map[parameter_value][0].append(cost)
    target_map[parameter_value][1].append(elapsed_time)

    elapsed_wall = time.perf_counter() - wall_start
    eta_seconds = (elapsed_wall / float(completed_count)) * float(total_jobs - completed_count)
    progress_pct = 100.0 * float(completed_count) / float(total_jobs)
    print(
        f"\r  Progress: [{completed_count:3d}/{total_jobs}] ({progress_pct:5.1f}%) | "
        f"Elapsed {elapsed_wall:5.1f}s | ETA {eta_seconds:5.1f}s | "
        f"Last: {algorithm_name.upper()}={parameter_value}   ",
        end="",
        flush=True,
    )


def run_param_sweeps(grid, seeds, default_cache=None):
    """Parameter Sensitivity Study: GA p_mut & ACO rho (1 parallel batch across all cores) -> CSV."""
    total_bits = grid.total_chromosome_bits
    num_seeds = len(seeds)
    cost_divisor, _, num_fmt, _ = get_display_scaling(grid)
    default_pmut = GA_PMUT[grid.mode]
    default_rho = ACO_RHO[grid.mode]

    # Collect all non-cached GA & ACO sweep tasks into ONE unified parallel batch
    sweep_jobs = []
    for p_mut in GA_PMUT_SWEEP[grid.mode]:
        is_cached = (default_cache is not None) and (abs(p_mut - default_pmut) < 1e-12)
        if not is_cached:
            for seed in seeds:
                sweep_jobs.append(("ga", seed, p_mut))

    for rho in ACO_RHO_SWEEP:
        is_cached = (default_cache is not None) and (abs(rho - default_rho) < 1e-12)
        if not is_cached:
            for seed in seeds:
                sweep_jobs.append(("aco", seed, rho))

    ga_results_map = {}
    aco_results_map = {}
    total_jobs = len(sweep_jobs)
    workers = min(MAX_WORKERS, max(1, total_jobs))
    wall_start = time.perf_counter()

    print(
        f"\n=== PARAMETER SENSITIVITY SWEEPS ({total_jobs} runs across {workers}/{CPU_COUNT} CPU cores) ===",
        flush=True,
    )

    if total_jobs > 0:
        completed_count = 0
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_worker,
                initargs=(grid,),
            ) as pool:
                futures = []
                for job in sweep_jobs:
                    futures.append(pool.submit(execute_worker_job, job))
                for future in concurrent.futures.as_completed(futures):
                    completed_count += 1
                    record_sweep_result(
                        future.result(), ga_results_map, aco_results_map,
                        completed_count, total_jobs, wall_start,
                    )
        else:
            init_worker(grid)
            for job in sweep_jobs:
                completed_count += 1
                record_sweep_result(
                    execute_worker_job(job), ga_results_map, aco_results_map,
                    completed_count, total_jobs, wall_start,
                )
        print()

    batch_wall = time.perf_counter() - wall_start
    print(f"--- PARAMETER STUDY A: GA p_mut ({num_seeds} seeds each | batch wall {batch_wall:.2f}s) ---")
    ga_rows = []
    for p_mut in GA_PMUT_SWEEP[grid.mode]:
        if (default_cache is not None) and (abs(p_mut - default_pmut) < 1e-12):
            cost_list = default_cache["ga_costs"]
            time_list = default_cache["ga_times"]
        else:
            cost_list = ga_results_map[p_mut][0]
            time_list = ga_results_map[p_mut][1]

        best_val, mean_val, std_val, worst_val = compute_summary_stats(cost_list)
        mean_time, _ = compute_mean_and_std(time_list)
        expected_flips = p_mut * float(total_bits)
        print(
            f"  p_mut={p_mut:6.3f} (~{expected_flips:4.1f} flips) | "
            f"Best={format(best_val / cost_divisor, num_fmt).strip()}  "
            f"Mean={format(mean_val / cost_divisor, num_fmt).strip()}  "
            f"Std={format(std_val / cost_divisor, num_fmt).strip()} | {mean_time:.3f}s",
            flush=True,
        )
        ga_rows.append({
            "p_mut": p_mut,
            "expected_flips": round(expected_flips, 2),
            "best_rm": round(best_val, 2),
            "mean_rm": round(mean_val, 2),
            "std_rm": round(std_val, 2),
            "worst_rm": round(worst_val, 2),
            "mean_time_s": round(mean_time, 5),
        })

    print(f"\n--- PARAMETER STUDY B: ACO rho ({num_seeds} seeds each) ---")
    aco_rows = []
    for rho in ACO_RHO_SWEEP:
        if (default_cache is not None) and (abs(rho - default_rho) < 1e-12):
            cost_list = default_cache["aco_costs"]
            time_list = default_cache["aco_times"]
        else:
            cost_list = aco_results_map[rho][0]
            time_list = aco_results_map[rho][1]

        best_val, mean_val, std_val, worst_val = compute_summary_stats(cost_list)
        mean_time, _ = compute_mean_and_std(time_list)
        print(
            f"  rho={rho:5.2f} | "
            f"Best={format(best_val / cost_divisor, num_fmt).strip()}  "
            f"Mean={format(mean_val / cost_divisor, num_fmt).strip()}  "
            f"Std={format(std_val / cost_divisor, num_fmt).strip()} | {mean_time:.3f}s",
            flush=True,
        )
        aco_rows.append({
            "rho": rho,
            "best_rm": round(best_val, 2),
            "mean_rm": round(mean_val, 2),
            "std_rm": round(std_val, 2),
            "worst_rm": round(worst_val, 2),
            "mean_time_s": round(mean_time, 5),
        })

    ga_csv_path = os.path.join(BASE_DIRECTORY, f"{grid.file_prefix}param_ga.csv")
    aco_csv_path = os.path.join(BASE_DIRECTORY, f"{grid.file_prefix}param_aco.csv")
    write_dict_rows_csv(ga_csv_path, ga_rows)
    write_dict_rows_csv(aco_csv_path, aco_rows)
    print(f"Saved -> {ga_csv_path}\nSaved -> {aco_csv_path}")
    return ga_rows, aco_rows
