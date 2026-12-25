"""
uc_model.py — Shared Power System Engine in Plain C-Style Python (Structs + Level 1 + Level 2)
Contains ZERO dataset-specific constants and ZERO pandas I/O.
  - Mode A (Academic Benchmark)  data lives in : model_kazarlis.py
  - Mode B (Peninsular Malaysia) data lives in : model_gso.py

Each generator's threshold gene is a native 4-bit unsigned integer q_i in 0b0000..0b1111 (0..15):
  b_i     = q_i / 15.0  in [0, 1]
  D_cut,i = cut_in_base_mw + cut_in_step_mw * q_i  [MW]
"""

import os
from dataclasses import dataclass

BASE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))

# ===========================================================================
# Shared Global Constants (Bit Width, Horizon, Reserve Rule)
# ===========================================================================
BITS_PER_GENERATOR        = 4
FOUR_BIT_MASK             = (1 << BITS_PER_GENERATOR) - 1   # 0b1111 = 15 (max 4-bit unsigned value)
HOURS_PER_DAY             = 24
SPINNING_RESERVE_FRACTION = 0.10                            # 10% N-1 spinning reserve requirement
EXCHANGE_RATE_RM_PER_USD  = 4.307



# ===========================================================================
# Plain Data Structs (C-Style Struct Containers)
# ===========================================================================
@dataclass(frozen=True)
class Generator:
    station_name: str
    fuel_type: str
    generator_class: str
    min_power_mw: float
    max_power_mw: float
    fuel_no_load_rm_per_hour: float
    fuel_linear_rm_per_mwh: float
    fuel_quadratic_rm_per_mw2_hour: float
    variable_maintenance_rm_per_mwh: float
    labour_cost_rm_per_hour: float
    startup_cost_rm: float


@dataclass(frozen=True)
class DayProfile:
    date_label: str
    gross_demand_mw: tuple
    solar_generation_mw: tuple
    net_demand_mw: tuple
    actual_coal_mw: tuple
    actual_gas_mw: tuple
    actual_hydro_mw: tuple


@dataclass(frozen=True)
class GridModel:
    mode: str
    file_prefix: str
    title: str
    generators: tuple
    initial_online_states: object        # Fixed t=0 states (kazarlis) or None (periodic midnight)
    total_dispatchable_mw: float
    solar_capacity_mw: float
    solar_station_count: int
    cut_in_base_mw: float
    cut_in_step_mw: float
    cut_in_span_mw: float
    hydro_daily_cap_mwh: object
    penalty_blackout_rm_per_mwh: float
    penalty_reserve_deficit_rm_per_mwh: float
    penalty_wasted_capacity_rm_per_mwh: float
    penalty_overgeneration_rm_per_mwh: float
    penalty_hydro_excess_rm_per_mwh: float
    all_days: tuple
    day_profiles: dict
    peak_day: str
    low_day: str
    training_days: tuple
    has_real_gso_data: bool
    gso_fuel_operating_rates: object
    grid_statistics: dict

    @property
    def num_generators(self):
        return len(self.generators)

    @property
    def total_chromosome_bits(self):
        return len(self.generators) * BITS_PER_GENERATOR


# ===========================================================================
# Direct 4-Bit Integer Mapping & Separated Level-1 / Level-2 Functions
# ===========================================================================
def format_binary_chromosome(q_values):
    """Format N 4-bit integers as space-separated binary words (e.g. '0000 1010 ...')."""
    words = []
    for q_value in q_values:
        words.append(f"{q_value:04b}")
    return " ".join(words)


def cut_in_thresholds_from_integers(q_values, grid):
    """Map 4-bit integers q_i in 0b0000..0b1111 directly to cut-in thresholds D_cut,i (MW)."""
    thresholds = []
    for q_value in q_values:
        thresholds.append(grid.cut_in_base_mw + grid.cut_in_step_mw * q_value)
    return thresholds


def cut_in_thresholds_from_fractions(normalized_thresholds, grid):
    """Map continuous b_i in [0, 1] directly to cut-in thresholds D_cut,i (MW)."""
    thresholds = []
    for threshold in normalized_thresholds:
        thresholds.append(grid.cut_in_base_mw + grid.cut_in_span_mw * threshold)
    return thresholds


def compute_daily_schedule(cut_in_thresholds_mw, grid, day=None):
    """
    LEVEL 1 — Pure Scheduling Function (ZERO cost math inside):
      1. Commitment : u_i(t)   = u( D_net(t) - D_cut,i ) in {0, 1}
      2. Throttle   : alpha(t) = clip( [D_net(t) - sum u_i P_min,i] / [sum u_i(P_max,i - P_min,i)], 0, 1 )
      3. Dispatch   : G_i(t)   = u_i(t) * [ P_min,i + alpha(t) * (P_max,i - P_min,i) ]
      4. Fleet Sum  : S(b, t)  = sum G_i(t)  [MW]
    """
    if day is None:
        day = grid.peak_day
    net_demand_24h = grid.day_profiles[day].net_demand_mw
    generators     = grid.generators
    num_generators = grid.num_generators

    commitment_matrix         = []
    dispatch_matrix           = []
    hourly_supply_mw          = []
    hourly_online_capacity_mw = []
    hourly_alpha              = []
    generator_uptime_hours    = [0] * num_generators

    for hour in range(HOURS_PER_DAY):
        net_demand_mw = net_demand_24h[hour]

        # Step 1: ON/OFF commitment u_i(t) from cut-in thresholds D_cut,i
        current_hour_commitment = [0] * num_generators
        online_min_power_sum_mw = 0.0
        online_max_power_sum_mw = 0.0
        for generator_index in range(num_generators):
            if net_demand_mw >= cut_in_thresholds_mw[generator_index] - 1e-12:
                current_hour_commitment[generator_index] = 1
                online_min_power_sum_mw += generators[generator_index].min_power_mw
                online_max_power_sum_mw += generators[generator_index].max_power_mw

        # Step 2: Shared online headroom throttle alpha(t) in [0, 1]
        dispatchable_headroom_mw = online_max_power_sum_mw - online_min_power_sum_mw
        if dispatchable_headroom_mw > 1e-9:
            alpha = (net_demand_mw - online_min_power_sum_mw) / dispatchable_headroom_mw
        else:
            alpha = 0.0
        if alpha < 0.0:
            alpha = 0.0
        elif alpha > 1.0:
            alpha = 1.0

        # Step 3: Individual generator MW outputs G_i(t) and fleet sum S(b, t)
        hourly_generator_dispatch_mw = [0.0] * num_generators
        total_supply_mw = 0.0
        for generator_index in range(num_generators):
            if current_hour_commitment[generator_index] == 1:
                generator = generators[generator_index]
                generator_output_mw = generator.min_power_mw + alpha * (generator.max_power_mw - generator.min_power_mw)
                hourly_generator_dispatch_mw[generator_index] = generator_output_mw
                total_supply_mw += generator_output_mw
                generator_uptime_hours[generator_index] += 1

        commitment_matrix.append(current_hour_commitment)
        dispatch_matrix.append(hourly_generator_dispatch_mw)
        hourly_supply_mw.append(total_supply_mw)
        hourly_online_capacity_mw.append(online_max_power_sum_mw)
        hourly_alpha.append(alpha)

    return {
        "day": day,
        "net_demand_24h": net_demand_24h,
        "commitment_matrix": commitment_matrix,
        "dispatch_matrix": dispatch_matrix,
        "hourly_supply_mw": hourly_supply_mw,
        "hourly_online_capacity_mw": hourly_online_capacity_mw,
        "hourly_alpha": hourly_alpha,
        "generator_uptime_hours": generator_uptime_hours,
    }


def compute_daily_cost_rm(schedule, grid, day=None, return_full_breakdown=False):
    """
    LEVEL 2 — Pure Monolithic Cost Function in Ringgit Malaysia (RM/day):
      Takes the Level-1 `schedule` (commitment u_i(t) and dispatch G_i(t)) as direct input and computes:
        C_RM = sum[ Fuel(G_i) + Maintenance(G_i) + Labour(u_i) + Startup(u_i) ] + Guardrail Penalties
    """
    if day is None:
        day = schedule["day"]
    net_demand_24h            = schedule["net_demand_24h"]
    commitment_matrix         = schedule["commitment_matrix"]
    dispatch_matrix           = schedule["dispatch_matrix"]
    hourly_supply_mw          = schedule["hourly_supply_mw"]
    hourly_online_capacity_mw = schedule["hourly_online_capacity_mw"]
    hourly_alpha              = schedule["hourly_alpha"]
    generator_uptime_hours    = schedule["generator_uptime_hours"]

    generators         = grid.generators
    num_generators     = grid.num_generators
    reserve_multiplier = 1.0 + SPINNING_RESERVE_FRACTION

    fuel_cost_rm             = 0.0
    startup_cost_rm          = 0.0
    maintenance_cost_rm      = 0.0
    labour_cost_rm           = 0.0
    unmet_demand_mwh         = 0.0
    reserve_deficit_mwh      = 0.0
    wasted_capacity_mwh      = 0.0
    overgeneration_spill_mwh = 0.0
    coal_energy_mwh          = 0.0
    gas_energy_mwh           = 0.0
    hydro_energy_mwh         = 0.0
    hourly_coal_mw           = [0.0] * HOURS_PER_DAY
    hourly_gas_mw            = [0.0] * HOURS_PER_DAY
    hourly_hydro_mw          = [0.0] * HOURS_PER_DAY

    if grid.initial_online_states is not None:
        previous_hour_commitment = grid.initial_online_states
    else:
        previous_hour_commitment = commitment_matrix[0]

    for hour in range(HOURS_PER_DAY):
        net_demand_mw        = net_demand_24h[hour]
        required_capacity_mw = reserve_multiplier * net_demand_mw
        current_commitment   = commitment_matrix[hour]
        current_dispatch     = dispatch_matrix[hour]

        for generator_index in range(num_generators):
            if current_commitment[generator_index] == 1:
                generator           = generators[generator_index]
                generator_output_mw = current_dispatch[generator_index]   # G_i(t) from Level 1

                fuel_cost_rm += (
                    generator.fuel_no_load_rm_per_hour
                    + generator.fuel_linear_rm_per_mwh * generator_output_mw
                    + generator.fuel_quadratic_rm_per_mw2_hour * generator_output_mw * generator_output_mw
                )
                maintenance_cost_rm += generator.variable_maintenance_rm_per_mwh * generator_output_mw
                labour_cost_rm      += generator.labour_cost_rm_per_hour
                if previous_hour_commitment[generator_index] == 0:
                    startup_cost_rm += generator.startup_cost_rm

                if generator.fuel_type == "Water":
                    hydro_energy_mwh      += generator_output_mw
                    hourly_hydro_mw[hour] += generator_output_mw
                elif generator.fuel_type == "Coal":
                    coal_energy_mwh      += generator_output_mw
                    hourly_coal_mw[hour] += generator_output_mw
                else:
                    gas_energy_mwh      += generator_output_mw
                    hourly_gas_mw[hour] += generator_output_mw

        previous_hour_commitment = current_commitment

        total_supply_mw         = hourly_supply_mw[hour]
        online_max_power_sum_mw = hourly_online_capacity_mw[hour]

        if total_supply_mw < net_demand_mw:
            unmet_demand_mwh += net_demand_mw - total_supply_mw
        elif total_supply_mw > net_demand_mw:
            overgeneration_spill_mwh += total_supply_mw - net_demand_mw

        if online_max_power_sum_mw < required_capacity_mw:
            reserve_deficit_mwh += required_capacity_mw - online_max_power_sum_mw
        else:
            wasted_capacity_mwh += online_max_power_sum_mw - required_capacity_mw

    hydro_cap_mwh = grid.hydro_daily_cap_mwh
    if hydro_cap_mwh is not None and hydro_energy_mwh > hydro_cap_mwh:
        hydro_excess_mwh = hydro_energy_mwh - hydro_cap_mwh
    else:
        hydro_excess_mwh = 0.0

    operating_cost_rm = fuel_cost_rm + startup_cost_rm + maintenance_cost_rm + labour_cost_rm
    penalty_cost_rm   = (
        grid.penalty_blackout_rm_per_mwh * unmet_demand_mwh
        + grid.penalty_reserve_deficit_rm_per_mwh * reserve_deficit_mwh
        + grid.penalty_wasted_capacity_rm_per_mwh * wasted_capacity_mwh
        + grid.penalty_overgeneration_rm_per_mwh * overgeneration_spill_mwh
        + grid.penalty_hydro_excess_rm_per_mwh * hydro_excess_mwh
    )
    if not return_full_breakdown:
        return operating_cost_rm + penalty_cost_rm

    is_feasible = (
        unmet_demand_mwh <= 1e-6
        and reserve_deficit_mwh <= 1e-6
        and overgeneration_spill_mwh <= 1e-6
    )
    return {
        "day": day,
        "total_rm": operating_cost_rm + penalty_cost_rm,
        "operating_rm": operating_cost_rm,
        "fuel_rm": fuel_cost_rm,
        "startup_rm": startup_cost_rm,
        "maintenance_rm": maintenance_cost_rm,
        "labour_rm": labour_cost_rm,
        "penalty_rm": penalty_cost_rm,
        "unmet_demand_mwh": unmet_demand_mwh,
        "reserve_deficit_mwh": reserve_deficit_mwh,
        "wasted_capacity_mwh": wasted_capacity_mwh,
        "overgeneration_spill_mwh": overgeneration_spill_mwh,
        "hydro_excess_mwh": hydro_excess_mwh,
        "coal_energy_mwh": coal_energy_mwh,
        "gas_energy_mwh": gas_energy_mwh,
        "hydro_energy_mwh": hydro_energy_mwh,
        "solar_energy_mwh": sum(grid.day_profiles[day].solar_generation_mw),
        "hourly_coal_mw": hourly_coal_mw,
        "hourly_gas_mw": hourly_gas_mw,
        "hourly_hydro_mw": hourly_hydro_mw,
        "total_uptime_hours": sum(generator_uptime_hours),
        "generator_uptime_hours": generator_uptime_hours,
        "feasible": is_feasible,
        "zero_blackout": (unmet_demand_mwh <= 1e-6),
        "commitment_matrix": commitment_matrix,
        "dispatch_matrix": dispatch_matrix,
        "hourly_supply_mw": hourly_supply_mw,
        "hourly_online_capacity_mw": hourly_online_capacity_mw,
        "hourly_alpha": hourly_alpha,
    }


def simulate_day(cut_in_thresholds_mw, grid, day=None, return_full_breakdown=False):
    """Explicit 2-Level Composition: Level 1 (schedule) plugged directly into Level 2 (RM cost)."""
    schedule = compute_daily_schedule(cut_in_thresholds_mw, grid, day=day)
    return compute_daily_cost_rm(schedule, grid, day=day, return_full_breakdown=return_full_breakdown)


def evaluate_integer_chromosome_rm(q_values, grid):
    """Training fitness evaluation directly from 4-bit integer array q[0..N-1]."""
    cut_in_thresholds_mw = cut_in_thresholds_from_integers(q_values, grid)
    total_training_cost = 0.0
    for day in grid.training_days:
        total_training_cost += simulate_day(cut_in_thresholds_mw, grid, day=day)
    return total_training_cost / float(len(grid.training_days))


def evaluate_fraction_thresholds_rm(normalized_thresholds, grid):
    """Training fitness evaluation from continuous float vector b[0..N-1] (for manual sweeps)."""
    cut_in_thresholds_mw = cut_in_thresholds_from_fractions(normalized_thresholds, grid)
    total_training_cost = 0.0
    for day in grid.training_days:
        total_training_cost += simulate_day(cut_in_thresholds_mw, grid, day=day)
    return total_training_cost / float(len(grid.training_days))


def evaluate_all_days_rm(cut_in_thresholds_mw, grid):
    """Evaluate a fixed threshold vector across all calendar days in grid.all_days."""
    daily_results = []
    total_cost_sum = 0.0
    operating_cost_sum = 0.0
    wasted_capacity_sum = 0.0
    zero_blackout_days = 0
    strict_feasible_days = 0

    for day in grid.all_days:
        result = simulate_day(cut_in_thresholds_mw, grid, day=day, return_full_breakdown=True)
        daily_results.append(result)
        total_cost_sum += result["total_rm"]
        operating_cost_sum += result["operating_rm"]
        wasted_capacity_sum += result["wasted_capacity_mwh"]
        if result["zero_blackout"]:
            zero_blackout_days += 1
        if result["feasible"]:
            strict_feasible_days += 1

    num_days = float(len(daily_results))
    return {
        "per_day": daily_results,
        "mean_total_rm": total_cost_sum / num_days,
        "mean_operating_rm": operating_cost_sum / num_days,
        "mean_wasted_capacity_mwh": wasted_capacity_sum / num_days,
        "zero_blackout_days": zero_blackout_days,
        "strict_feasible_days": strict_feasible_days,
    }
