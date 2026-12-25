"""
model_gso.py — Mode B Data Loader: Real Peninsular Malaysia National Grid (Plain C-Style Python)
Loads 100% Malaysia-only data from 3 local CSV files inside EEM349_Project_G13_Code/:
  1. gso_power_stations_taac2024.csv               (https://www.gso.org.my/SystemData/PowerStation.aspx)
  2. SystemDemand(01-Nov-2026_to_01-Dec-2026).csv  (https://www.gso.org.my/SystemData/SystemDemand.aspx)
  3. gso_currentgen_1month.csv                     (https://www.gso.org.my/SystemData/CurrentGen.aspx)

Zero Kazarlis academic benchmark logic lives in this file.
"""

import os

import pandas as pd

from uc_model import (
    BASE_DIRECTORY,
    FOUR_BIT_MASK,
    HOURS_PER_DAY,
    EXCHANGE_RATE_RM_PER_USD,
    DayProfile,
    Generator,
    GridModel,
)

# ===========================================================================
# Local Real-Data CSV Paths (All Inside EEM349_Project_G13_Code/)
# ===========================================================================
STATIONS_CSV_PATH   = os.path.join(BASE_DIRECTORY, "gso_power_stations_taac2024.csv")
DEMAND_CSV_PATH     = os.path.join(BASE_DIRECTORY, "SystemDemand(01-Nov-2026_to_01-Dec-2026).csv")
GENERATION_CSV_PATH = os.path.join(BASE_DIRECTORY, "gso_currentgen_1month.csv")

# ===========================================================================
# Global Constants — Malaysian RP4 (2025-2027) Regulated Tariffs & Penalties
# Source: Single Buyer Malaysia & Suruhanjaya Tenaga (singlebuyer.com.my, st.gov.my)
# ===========================================================================
COAL_PRICE_USD_PER_METRIC_TON    = 97.00
COAL_ENERGY_MMBTU_PER_METRIC_TON = 21.83                  # 5,500 kcal/kg GAR Malaysian coal grade
COAL_PRICE_RM_PER_MMBTU          = (COAL_PRICE_USD_PER_METRIC_TON * EXCHANGE_RATE_RM_PER_USD) / COAL_ENERGY_MMBTU_PER_METRIC_TON
GAS_TIER1_PRICE_RM_PER_MMBTU     = 35.00                  # Tier 1 regulated piped gas (<800 mmscfd)
GAS_TIER2_PRICE_RM_PER_MMBTU     = 46.00                  # Tier 2 LNG / 13% Brent indexed gas (>800 mmscfd)
GAS_MID_PRICE_RM_PER_MMBTU       = 0.5 * (GAS_TIER1_PRICE_RM_PER_MMBTU + GAS_TIER2_PRICE_RM_PER_MMBTU)
RP4_BASE_GENERATION_RM_PER_MWH   = 324.20                 # 32.42 sen/kWh RP4 base generation charge

GSO_HYDRO_DAILY_CAP_MWH          = 18000.0
GSO_PENALTY_BLACKOUT             = 50000.0
GSO_PENALTY_RESERVE_DEFICIT      = 10000.0
GSO_PENALTY_WASTED_CAPACITY      = 50.0
GSO_PENALTY_OVERGENERATION       = 20000.0
GSO_PENALTY_HYDRO_EXCESS         = 2000.0

# Malaysian plant-class techno-economic lookup (ST Malaysian ESI stats & TNB specs)
# Tuple order:
#   (heat_rate_mmbtu_per_mwh, fuel_price_rm_per_mmbtu, variable_maintenance_rm_per_mwh,
#    min_output_fraction, startup_cost_rm_per_mw, no_load_fuel_rm_per_mw_hour, labour_rm_per_mw_hour)
MALAYSIA_PLANT_CLASS_PARAMETERS = {
    "Coal-USC": (8.5,  COAL_PRICE_RM_PER_MMBTU,      18.0, 0.40, 150.0, 18.0, 1.2),
    "Coal-Sub": (9.5,  COAL_PRICE_RM_PER_MMBTU,      22.0, 0.40, 160.0, 20.0, 1.3),
    "Hydro":    (0.0,  0.0,                           6.0, 0.10,   5.0,  2.0, 0.6),
    "CCGT-New": (6.5,  GAS_TIER1_PRICE_RM_PER_MMBTU, 11.0, 0.35,  65.0, 14.0, 0.8),
    "CCGT-Mid": (7.2,  GAS_MID_PRICE_RM_PER_MMBTU,   14.0, 0.35,  75.0, 16.0, 0.9),
    "CCGT-Old": (7.8,  GAS_TIER2_PRICE_RM_PER_MMBTU, 16.0, 0.35,  80.0, 18.0, 1.0),
    "Gas-Conv": (9.2,  GAS_TIER2_PRICE_RM_PER_MMBTU, 20.0, 0.35, 110.0, 22.0, 1.1),
    "Gas-OCGT": (10.2, GAS_TIER2_PRICE_RM_PER_MMBTU, 24.0, 0.20,  45.0, 25.0, 0.8),
}

GENERATOR_CLASS_SORT_ORDER = {
    "Coal-USC": 0, "Coal-Sub": 1, "Hydro": 2, "CCGT-New": 3,
    "CCGT-Mid": 4, "CCGT-Old": 5, "Gas-Conv": 6, "Gas-OCGT": 7,
}


# ===========================================================================
# Plain C-Style Station Classification & Helper Functions
# ===========================================================================
def _generator_sort_key(generator):
    return (
        GENERATOR_CLASS_SORT_ORDER[generator.generator_class],
        -generator.max_power_mw,
        generator.station_name,
    )


def _gas_marginal_cost_key(generator):
    return generator.fuel_linear_rm_per_mwh + generator.variable_maintenance_rm_per_mwh


def _classify_station(fuel_type, plant_type, ppa_expiry_year):
    if fuel_type == "Coal":
        if ppa_expiry_year >= 2040:
            return "Coal-USC"
        return "Coal-Sub"
    if fuel_type == "Water":
        return "Hydro"
    if plant_type == "OCGT":
        return "Gas-OCGT"
    if plant_type == "Conventional Thermal":
        return "Gas-Conv"
    if ppa_expiry_year >= 2036:
        return "CCGT-New"
    if ppa_expiry_year >= 2026:
        return "CCGT-Mid"
    return "CCGT-Old"


def _shorten_station_name(station_name, plant_type):
    suffixes = (
        " Sdn Bhd", " Sdn. Bhd.", " Power Plant (Block 1, 2, 3)",
        " (under extension)", " Consortium", ", Port Dickson",
    )
    for suffix in suffixes:
        station_name = station_name.replace(suffix, "")

    station_name = station_name.replace("Kapar Energy Ventures", "Kapar EV")
    station_name = station_name.replace("Southern Power Generation", "Southern Power")
    station_name = station_name.replace("Kuala Langat Power Plant", "Kuala Langat")

    if "PD1" in plant_type or "PD2" in plant_type:
        return f"{station_name} ({plant_type.split()[-1]})"
    if "U3-U6" in plant_type:
        return f"{station_name} (Coal U3-U6)"
    if plant_type == "Conventional Thermal":
        return f"{station_name} (Gas Conv)"
    return station_name


def _capacity_weighted_operating_rate(generator_subset):
    weighted_cost_sum = 0.0
    total_capacity_mw = 0.0
    for generator in generator_subset:
        fixed_per_mwh = (generator.fuel_no_load_rm_per_hour + generator.labour_cost_rm_per_hour) / generator.max_power_mw
        full_load_rate = generator.fuel_linear_rm_per_mwh + generator.variable_maintenance_rm_per_mwh + fixed_per_mwh
        weighted_cost_sum += full_load_rate * generator.max_power_mw
        total_capacity_mw += generator.max_power_mw
    return weighted_cost_sum / total_capacity_mw


# ===========================================================================
# Main Loader & Real GSO Operating-Cost Benchmark
# ===========================================================================
def load_gso_grid():
    """Load the 33-station Peninsular Malaysia GridModel directly from the 3 GSO CSV files."""
    # 1) Power stations table (gso_power_stations_taac2024.csv)
    stations_table      = pd.read_csv(STATIONS_CSV_PATH, encoding="utf-8-sig")
    is_solar_station    = stations_table["fuel"].str.strip() == "Solar"
    solar_capacity_mw   = float(stations_table.loc[is_solar_station, "capacity_mw"].sum())
    solar_station_count = int(is_solar_station.sum())

    dispatchable_generators = []
    for station_row in stations_table.loc[~is_solar_station].itertuples(index=False):
        station_name    = str(station_row.name).strip()
        fuel_type       = str(station_row.fuel).strip()
        plant_type      = str(station_row.type).strip()
        rated_power_mw  = float(station_row.capacity_mw)
        ppa_expiry_year = int(str(station_row.ppa_sla_expiry_year).strip().split()[0])
        generator_class = _classify_station(fuel_type, plant_type, ppa_expiry_year)

        params = MALAYSIA_PLANT_CLASS_PARAMETERS[generator_class]
        heat_rate_mmbtu_per_mwh         = params[0]
        fuel_price_rm_per_mmbtu         = params[1]
        variable_maintenance_rm_per_mwh = params[2]
        min_output_fraction             = params[3]
        startup_cost_rm_per_mw          = params[4]
        no_load_fuel_rm_per_mw_hour     = params[5]
        labour_rm_per_mw_hour           = params[6]

        linear_fuel_cost_rm_per_mwh = heat_rate_mmbtu_per_mwh * fuel_price_rm_per_mmbtu
        dispatchable_generators.append(Generator(
            station_name=_shorten_station_name(station_name, plant_type),
            fuel_type=fuel_type,
            generator_class=generator_class,
            min_power_mw=round(min_output_fraction * rated_power_mw, 2),
            max_power_mw=rated_power_mw,
            fuel_no_load_rm_per_hour=no_load_fuel_rm_per_mw_hour * rated_power_mw,
            fuel_linear_rm_per_mwh=linear_fuel_cost_rm_per_mwh,
            fuel_quadratic_rm_per_mw2_hour=0.004 * linear_fuel_cost_rm_per_mwh / max(rated_power_mw, 1.0),
            variable_maintenance_rm_per_mwh=variable_maintenance_rm_per_mwh,
            labour_cost_rm_per_hour=labour_rm_per_mw_hour * rated_power_mw,
            startup_cost_rm=startup_cost_rm_per_mw * rated_power_mw,
        ))

    dispatchable_generators.sort(key=_generator_sort_key)
    generators = tuple(dispatchable_generators)

    total_dispatchable_capacity_mw = 0.0
    for generator in generators:
        total_dispatchable_capacity_mw += generator.max_power_mw

    # 2) Real 10-min demand & fuel mix aggregated to hourly means via pandas
    demand_table     = pd.read_csv(DEMAND_CSV_PATH, encoding="utf-8-sig")
    demand_timestamp = pd.to_datetime(demand_table["DT"].str.strip(), format="%d-%m-%y %H:%M")
    hourly_demand_mean = (
        demand_table.assign(day=demand_timestamp.dt.strftime("%Y-%m-%d"), hour=demand_timestamp.dt.hour)
                    .groupby(["day", "hour"])["MW"].mean()
    )

    generation_table = pd.read_csv(GENERATION_CSV_PATH, encoding="utf-8-sig")
    fuel_columns     = ["Coal", "Gas", "CoGen", "Oil", "Hydro", "Solar", "Total_MW"]
    fuel_peak_mw     = {}
    for column in fuel_columns:
        fuel_peak_mw[column] = float(generation_table[column].max())

    hourly_generation_mean = (
        generation_table.assign(
            day=generation_table["DT"].str[:10],
            hour=generation_table["DT"].str[11:13].astype(int),
        ).groupby(["day", "hour"])[fuel_columns].mean()
    )

    all_days = tuple(sorted(hourly_generation_mean.index.get_level_values("day").unique()))
    day_profiles = {}
    for day in all_days:
        day_generation        = hourly_generation_mean.loc[day]
        total_demand_list     = []
        solar_generation_list = []
        net_demand_list       = []
        coal_actual_list      = []
        gas_actual_list       = []
        hydro_actual_list     = []

        for hour in range(HOURS_PER_DAY):
            gross_mw = float(hourly_demand_mean.get((day, hour), day_generation.at[hour, "Total_MW"]))
            solar_mw = float(day_generation.at[hour, "Solar"])
            total_demand_list.append(gross_mw)
            solar_generation_list.append(solar_mw)
            net_demand_list.append(gross_mw - solar_mw)
            coal_actual_list.append(float(day_generation.at[hour, "Coal"]))
            gas_actual_list.append(float(day_generation.at[hour, "Gas"]))
            hydro_actual_list.append(float(day_generation.at[hour, "Hydro"]))

        day_profiles[day] = DayProfile(
            day,
            tuple(total_demand_list),
            tuple(solar_generation_list),
            tuple(net_demand_list),
            tuple(coal_actual_list),
            tuple(gas_actual_list),
            tuple(hydro_actual_list),
        )

    # 3) Find peak day, low day, and 31-day hourly net demand bounds
    peak_day                 = all_days[0]
    peak_day_max             = max(day_profiles[peak_day].gross_demand_mw)
    low_day                  = all_days[0]
    low_day_min              = min(day_profiles[low_day].net_demand_mw)
    min_hourly_net_demand_mw = low_day_min
    max_hourly_net_demand_mw = max(day_profiles[all_days[0]].net_demand_mw)

    for day in all_days:
        day_gross_max = max(day_profiles[day].gross_demand_mw)
        day_net_min   = min(day_profiles[day].net_demand_mw)
        day_net_max   = max(day_profiles[day].net_demand_mw)
        if day_gross_max > peak_day_max:
            peak_day_max = day_gross_max
            peak_day = day
        if day_net_min < low_day_min:
            low_day_min = day_net_min
            low_day = day
        if day_net_min < min_hourly_net_demand_mw:
            min_hourly_net_demand_mw = day_net_min
        if day_net_max > max_hourly_net_demand_mw:
            max_hourly_net_demand_mw = day_net_max

    # 4) 4-bit quantization window [cut_in_base_mw .. cut_in_top_mw] bracketing the real 31-day net load
    cut_in_base_mw = float(int(min_hourly_net_demand_mw // 100) * 100)            # 12,600 MW (< 12,698 MW min)
    cut_in_top_mw  = float((int(max_hourly_net_demand_mw // 100) + 1) * 100)      # 21,600 MW (> 21,509 MW max)
    cut_in_span_mw = cut_in_top_mw - cut_in_base_mw                               #  9,000 MW active load swing
    cut_in_step_mw = cut_in_span_mw / float(FOUR_BIT_MASK)                        #    600 MW per 4-bit step

    monthly_peak_demand_mw    = float(demand_table["MW"].max())
    monthly_average_demand_mw = float(demand_table["MW"].mean())
    sum_of_fuel_peaks_mw      = (
        fuel_peak_mw["Coal"] + fuel_peak_mw["Gas"] + fuel_peak_mw["Hydro"]
        + fuel_peak_mw["Solar"] + fuel_peak_mw["CoGen"] + fuel_peak_mw["Oil"]
    )
    peak_day_demand_24h = day_profiles[peak_day].gross_demand_mw

    # 5) Capacity-weighted operating rates for real GSO actual fuel-mix comparison
    coal_generators  = []
    gas_generators   = []
    hydro_generators = []
    for generator in generators:
        if generator.fuel_type == "Coal":
            coal_generators.append(generator)
        elif generator.fuel_type == "Water":
            hydro_generators.append(generator)
        else:
            gas_generators.append(generator)
    gas_generators.sort(key=_gas_marginal_cost_key)

    gso_fuel_operating_rates = (
        _capacity_weighted_operating_rate(coal_generators),
        _capacity_weighted_operating_rate(gas_generators[:9]),
        _capacity_weighted_operating_rate(hydro_generators),
    )

    return GridModel(
        mode="gso",
        file_prefix="gso_",
        title=f"Real Peninsular Malaysia Grid — {len(generators)} TAAC 2024 Stations + {len(all_days)}-Day GSO Data",
        generators=generators,
        initial_online_states=None,
        total_dispatchable_mw=total_dispatchable_capacity_mw,
        solar_capacity_mw=solar_capacity_mw,
        solar_station_count=solar_station_count,
        cut_in_base_mw=cut_in_base_mw,
        cut_in_step_mw=cut_in_step_mw,
        cut_in_span_mw=cut_in_span_mw,
        hydro_daily_cap_mwh=GSO_HYDRO_DAILY_CAP_MWH,
        penalty_blackout_rm_per_mwh=GSO_PENALTY_BLACKOUT,
        penalty_reserve_deficit_rm_per_mwh=GSO_PENALTY_RESERVE_DEFICIT,
        penalty_wasted_capacity_rm_per_mwh=GSO_PENALTY_WASTED_CAPACITY,
        penalty_overgeneration_rm_per_mwh=GSO_PENALTY_OVERGENERATION,
        penalty_hydro_excess_rm_per_mwh=GSO_PENALTY_HYDRO_EXCESS,
        all_days=all_days,
        day_profiles=day_profiles,
        peak_day=peak_day,
        low_day=low_day,
        training_days=(low_day, peak_day),
        has_real_gso_data=True,
        gso_fuel_operating_rates=gso_fuel_operating_rates,
        grid_statistics={
            "num_days": len(all_days),
            "start_day": all_days[0],
            "end_day": all_days[-1],
            "peak_demand_mw": monthly_peak_demand_mw,
            "min_demand_mw": float(demand_table["MW"].min()),
            "average_demand_mw": monthly_average_demand_mw,
            "min_hourly_net_demand_mw": min_hourly_net_demand_mw,
            "max_hourly_net_demand_mw": max_hourly_net_demand_mw,
            "load_factor": monthly_average_demand_mw / monthly_peak_demand_mw,
            "peak_day_load_factor": (sum(peak_day_demand_24h) / float(HOURS_PER_DAY)) / max(peak_day_demand_24h),
            "utilization_factor": monthly_peak_demand_mw / total_dispatchable_capacity_mw,
            "total_utilization_factor": monthly_peak_demand_mw / (total_dispatchable_capacity_mw + solar_capacity_mw),
            "reserve_margin": (total_dispatchable_capacity_mw - monthly_peak_demand_mw) / monthly_peak_demand_mw,
            "fuel_peak_mw": fuel_peak_mw,
            "sum_of_fuel_peaks_mw": sum_of_fuel_peaks_mw,
            "diversity_factor": sum_of_fuel_peaks_mw / fuel_peak_mw["Total_MW"],
        },
    )


def actual_gso_operating_cost_rm(grid, day=None):
    """Estimate actual Peninsular Malaysia daily operating cost from real GSO Coal/Gas/Hydro MWh."""
    if not grid.has_real_gso_data or grid.gso_fuel_operating_rates is None:
        return None
    if day is None:
        day = grid.peak_day
    day_profile = grid.day_profiles[day]

    coal_rate_rm_per_mwh  = grid.gso_fuel_operating_rates[0]
    gas_rate_rm_per_mwh   = grid.gso_fuel_operating_rates[1]
    hydro_rate_rm_per_mwh = grid.gso_fuel_operating_rates[2]

    coal_energy_mwh  = sum(day_profile.actual_coal_mw)
    gas_energy_mwh   = sum(day_profile.actual_gas_mw)
    hydro_energy_mwh = sum(day_profile.actual_hydro_mw)
    solar_energy_mwh = sum(day_profile.solar_generation_mw)

    estimated_operating_rm = (
        coal_energy_mwh * coal_rate_rm_per_mwh
        + gas_energy_mwh * gas_rate_rm_per_mwh
        + hydro_energy_mwh * hydro_rate_rm_per_mwh
    )
    return {
        "day": day_profile.date_label,
        "operating_rm": estimated_operating_rm,
        "coal_mwh": coal_energy_mwh,
        "gas_mwh": gas_energy_mwh,
        "hydro_mwh": hydro_energy_mwh,
        "solar_mwh": solar_energy_mwh,
    }
