"""
uc_model.py — Power System Model ONLY (Data + Direct 4-Bit Ints + Level-1 & Level-2 Equations)
Each generator's threshold gene is a native 4-bit unsigned integer q_i in 0b0000..0b1111 (0..15):
  b_i     = q_i / 15.0  in [0, 1]
  D_cut,i = cut_in_base_mw + cut_in_step_mw * q_i  [MW]

Local Real-Data CSV Files Loaded by load_grid("gso") (all inside this tnb_uc/ folder):
  1. gso_power_stations_taac2024.csv               (https://www.gso.org.my/SystemData/PowerStation.aspx)
  2. SystemDemand(01-Nov-2026_to_01-Dec-2026).csv  (https://www.gso.org.my/SystemData/SystemDemand.aspx)
  3. gso_currentgen_1month.csv                     (https://www.gso.org.my/SystemData/CurrentGen.aspx)
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

BASE_DIRECTORY      = os.path.dirname(os.path.abspath(__file__))
STATIONS_CSV_PATH   = os.path.join(BASE_DIRECTORY, "gso_power_stations_taac2024.csv")
DEMAND_CSV_PATH     = os.path.join(BASE_DIRECTORY, "SystemDemand(01-Nov-2026_to_01-Dec-2026).csv")
GENERATION_CSV_PATH = os.path.join(BASE_DIRECTORY, "gso_currentgen_1month.csv")

# ===========================================================================
# Global Constants — Malaysian RP4 (2025-2027) Regulated Tariffs & Bit Width
# Source: Single Buyer Malaysia & Suruhanjaya Tenaga (singlebuyer.com.my, st.gov.my)
# ===========================================================================
BITS_PER_GENERATOR        = 4
FOUR_BIT_MASK             = (1 << BITS_PER_GENERATOR) - 1   # 0b1111 = 15 (max 4-bit unsigned value)
HOURS_PER_DAY             = 24
SPINNING_RESERVE_FRACTION = 0.10                            # 10% N-1 spinning reserve requirement

EXCHANGE_RATE_RM_PER_USD          = 4.307
COAL_PRICE_USD_PER_METRIC_TON     = 97.00
COAL_ENERGY_MMBTU_PER_METRIC_TON  = 21.83                   # 5,500 kcal/kg GAR Malaysian coal grade
COAL_PRICE_RM_PER_MMBTU           = (COAL_PRICE_USD_PER_METRIC_TON * EXCHANGE_RATE_RM_PER_USD) / COAL_ENERGY_MMBTU_PER_METRIC_TON
GAS_TIER1_PRICE_RM_PER_MMBTU      = 35.00                   # Tier 1 regulated piped gas (<800 mmscfd)
GAS_TIER2_PRICE_RM_PER_MMBTU      = 46.00                   # Tier 2 LNG / 13% Brent indexed gas (>800 mmscfd)
GAS_MID_PRICE_RM_PER_MMBTU        = 0.5 * (GAS_TIER1_PRICE_RM_PER_MMBTU + GAS_TIER2_PRICE_RM_PER_MMBTU)
RP4_BASE_GENERATION_RM_PER_MWH    = 324.20                  # 32.42 sen/kWh RP4 base generation charge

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


# ===========================================================================
# Typed Data Structs (C++-style plain data containers)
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
    gross_demand_mw: Tuple[float, ...]
    solar_generation_mw: Tuple[float, ...]
    net_demand_mw: Tuple[float, ...]
    actual_coal_mw: Tuple[float, ...]
    actual_gas_mw: Tuple[float, ...]
    actual_hydro_mw: Tuple[float, ...]


@dataclass(frozen=True)
class GridModel:
    mode: str
    file_prefix: str
    title: str
    generators: Tuple[Generator, ...]
    initial_online_states: Optional[Tuple[int, ...]]    # Fixed t=0 states (kazarlis) or None (periodic midnight)
    total_dispatchable_mw: float
    solar_capacity_mw: float
    solar_station_count: int
    cut_in_base_mw: float
    cut_in_step_mw: float
    cut_in_span_mw: float
    hydro_daily_cap_mwh: Optional[float]
    penalty_blackout_rm_per_mwh: float
    penalty_reserve_deficit_rm_per_mwh: float
    penalty_wasted_capacity_rm_per_mwh: float
    penalty_overgeneration_rm_per_mwh: float
    penalty_hydro_excess_rm_per_mwh: float
    all_days: Tuple[str, ...]
    day_profiles: Dict[str, DayProfile]
    peak_day: str
    low_day: str
    training_days: Tuple[str, ...]
    has_real_gso_data: bool
    gso_fuel_operating_rates: Optional[Tuple[float, float, float]]
    grid_statistics: Dict[str, object]

    @property
    def num_generators(self) -> int:
        return len(self.generators)

    @property
    def total_chromosome_bits(self) -> int:
        return len(self.generators) * BITS_PER_GENERATOR


# ===========================================================================
# 1. Mode A Loader: Academic Benchmark — Kazarlis (1996) + District X
# ===========================================================================
def _load_kazarlis_grid() -> GridModel:
    hourly_demand_mw = (
        700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
        1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
        1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
    )
    sector_peak_demand_mw = {"Residential": 620.0, "Commercial": 560.0, "Industrial": 575.0}

    generator_specifications = [
        ("Unit 1",  "Coal", "Coal-Base", 150.0, 455.0, 1000.0, 16.19, 0.00048, 15.0, 450.0, 4500.0),
        ("Unit 2",  "Coal", "Coal-Base", 150.0, 455.0,  970.0, 17.26, 0.00031, 15.0, 450.0, 5000.0),
        ("Unit 3",  "Gas",  "CCGT-Mid",   20.0, 130.0,  700.0, 16.60, 0.00200, 10.0, 280.0,  550.0),
        ("Unit 4",  "Gas",  "CCGT-Mid",   20.0, 130.0,  680.0, 16.50, 0.00211, 10.0, 280.0,  560.0),
        ("Unit 5",  "Gas",  "CCGT-Mid",   25.0, 162.0,  450.0, 19.70, 0.00398, 10.0, 280.0,  900.0),
        ("Unit 6",  "Gas",  "GT-Shldr",   20.0,  80.0,  370.0, 22.26, 0.00712, 12.0, 180.0,  170.0),
        ("Unit 7",  "Gas",  "GT-Shldr",   25.0,  85.0,  480.0, 27.74, 0.00079, 12.0, 180.0,  260.0),
        ("Unit 8",  "Gas",  "OCGT-Peak",  10.0,  55.0,  660.0, 25.92, 0.00413, 14.0, 120.0,   30.0),
        ("Unit 9",  "Gas",  "OCGT-Peak",  10.0,  55.0,  665.0, 27.27, 0.00222, 14.0, 120.0,   30.0),
        ("Unit 10", "Gas",  "OCGT-Peak",  10.0,  55.0,  670.0, 27.79, 0.00173, 14.0, 120.0,   30.0),
    ]

    generators = tuple(Generator(*row) for row in generator_specifications)
    total_installed_capacity_mw = sum(generator.max_power_mw for generator in generators)
    peak_demand_mw              = max(hourly_demand_mw)
    average_demand_mw           = sum(hourly_demand_mw) / float(HOURS_PER_DAY)
    zero_profile_24h            = (0.0,) * HOURS_PER_DAY

    return GridModel(
        mode="kazarlis",
        file_prefix="kazarlis_",
        title="Academic Benchmark — 10-Unit Kazarlis (1996) + District X",
        generators=generators,
        initial_online_states=(1, 1, 0, 0, 0, 0, 0, 0, 0, 0),
        total_dispatchable_mw=total_installed_capacity_mw,
        solar_capacity_mw=0.0,
        solar_station_count=0,
        cut_in_base_mw=0.0,
        cut_in_step_mw=100.0,
        cut_in_span_mw=1500.0,
        hydro_daily_cap_mwh=None,
        penalty_blackout_rm_per_mwh=5000.0,
        penalty_reserve_deficit_rm_per_mwh=1500.0,
        penalty_wasted_capacity_rm_per_mwh=25.0,
        penalty_overgeneration_rm_per_mwh=2000.0,
        penalty_hydro_excess_rm_per_mwh=0.0,
        all_days=("District-X",),
        day_profiles={
            "District-X": DayProfile(
                "District-X", hourly_demand_mw, zero_profile_24h, hourly_demand_mw,
                zero_profile_24h, zero_profile_24h, zero_profile_24h,
            )
        },
        peak_day="District-X",
        low_day="District-X",
        training_days=("District-X",),
        has_real_gso_data=False,
        gso_fuel_operating_rates=None,
        grid_statistics={
            "sector_peak_demand_mw": sector_peak_demand_mw,
            "peak_demand_mw": peak_demand_mw,
            "average_demand_mw": average_demand_mw,
            "diversity_factor": sum(sector_peak_demand_mw.values()) / peak_demand_mw,
            "load_factor": average_demand_mw / peak_demand_mw,
            "utilization_factor": peak_demand_mw / total_installed_capacity_mw,
            "reserve_margin": (total_installed_capacity_mw - peak_demand_mw) / peak_demand_mw,
        },
    )


# ===========================================================================
# 2. Mode B Loader: Real Peninsular Malaysia Grid (100% From 3 GSO CSVs)
# ===========================================================================
def _classify_station(fuel_type: str, plant_type: str, ppa_expiry_year: int) -> str:
    if fuel_type == "Coal":  return "Coal-USC" if ppa_expiry_year >= 2040 else "Coal-Sub"
    if fuel_type == "Water": return "Hydro"
    if plant_type == "OCGT": return "Gas-OCGT"
    if plant_type == "Conventional Thermal": return "Gas-Conv"
    return "CCGT-New" if ppa_expiry_year >= 2036 else ("CCGT-Mid" if ppa_expiry_year >= 2026 else "CCGT-Old")


def _shorten_station_name(station_name: str, plant_type: str) -> str:
    for suffix in (
        " Sdn Bhd", " Sdn. Bhd.", " Power Plant (Block 1, 2, 3)",
        " (under extension)", " Consortium", ", Port Dickson",
    ):
        station_name = station_name.replace(suffix, "")
    station_name = (
        station_name.replace("Kapar Energy Ventures", "Kapar EV")
                    .replace("Southern Power Generation", "Southern Power")
                    .replace("Kuala Langat Power Plant", "Kuala Langat")
    )
    if "PD1" in plant_type or "PD2" in plant_type: return f"{station_name} ({plant_type.split()[-1]})"
    if "U3-U6" in plant_type:                      return f"{station_name} (Coal U3-U6)"
    if plant_type == "Conventional Thermal":       return f"{station_name} (Gas Conv)"
    return station_name


def _load_gso_grid() -> GridModel:
    # 1) Stations table (gso_power_stations_taac2024.csv)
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
        (
            heat_rate_mmbtu_per_mwh,
            fuel_price_rm_per_mmbtu,
            variable_maintenance_rm_per_mwh,
            min_output_fraction,
            startup_cost_rm_per_mw,
            no_load_fuel_rm_per_mw_hour,
            labour_rm_per_mw_hour,
        ) = MALAYSIA_PLANT_CLASS_PARAMETERS[generator_class]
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

    generator_class_sort_order = {
        "Coal-USC": 0, "Coal-Sub": 1, "Hydro": 2, "CCGT-New": 3,
        "CCGT-Mid": 4, "CCGT-Old": 5, "Gas-Conv": 6, "Gas-OCGT": 7,
    }
    generators = tuple(sorted(
        dispatchable_generators,
        key=lambda generator: (
            generator_class_sort_order[generator.generator_class],
            -generator.max_power_mw,
            generator.station_name,
        ),
    ))
    total_dispatchable_capacity_mw = sum(generator.max_power_mw for generator in generators)

    # 2) Real 10-min demand & fuel mix aggregated to hourly means via pandas
    demand_table     = pd.read_csv(DEMAND_CSV_PATH, encoding="utf-8-sig")
    demand_timestamp = pd.to_datetime(demand_table["DT"].str.strip(), format="%d-%m-%y %H:%M")
    hourly_demand_mean = (
        demand_table.assign(day=demand_timestamp.dt.strftime("%Y-%m-%d"), hour=demand_timestamp.dt.hour)
                    .groupby(["day", "hour"])["MW"].mean()
    )

    generation_table = pd.read_csv(GENERATION_CSV_PATH, encoding="utf-8-sig")
    fuel_columns     = ["Coal", "Gas", "CoGen", "Oil", "Hydro", "Solar", "Total_MW"]
    fuel_peak_mw     = {column: float(generation_table[column].max()) for column in fuel_columns}
    hourly_generation_mean = (
        generation_table.assign(
            day=generation_table["DT"].str[:10],
            hour=generation_table["DT"].str[11:13].astype(int),
        ).groupby(["day", "hour"])[fuel_columns].mean()
    )

    all_days = tuple(sorted(hourly_generation_mean.index.get_level_values("day").unique()))
    day_profiles: Dict[str, DayProfile] = {}
    for day in all_days:
        day_generation = hourly_generation_mean.loc[day]
        total_demand_24h = tuple(
            float(hourly_demand_mean.get((day, hour), day_generation.at[hour, "Total_MW"]))
            for hour in range(HOURS_PER_DAY)
        )
        solar_generation_24h = tuple(float(day_generation.at[hour, "Solar"]) for hour in range(HOURS_PER_DAY))
        net_demand_24h       = tuple(total_demand_24h[hour] - solar_generation_24h[hour] for hour in range(HOURS_PER_DAY))
        day_profiles[day] = DayProfile(
            day,
            total_demand_24h,
            solar_generation_24h,
            net_demand_24h,
            tuple(float(day_generation.at[hour, "Coal"])  for hour in range(HOURS_PER_DAY)),
            tuple(float(day_generation.at[hour, "Gas"])   for hour in range(HOURS_PER_DAY)),
            tuple(float(day_generation.at[hour, "Hydro"]) for hour in range(HOURS_PER_DAY)),
        )

    peak_day = max(all_days, key=lambda day: max(day_profiles[day].gross_demand_mw))
    low_day  = min(all_days, key=lambda day: min(day_profiles[day].net_demand_mw))

    # 4-bit quantization window [cut_in_base_mw .. cut_in_top_mw] bracketing the real 31-day net load
    # (floored/ceiled to 100 MW so q=0 is always ON and q=15 is always OFF)
    min_hourly_net_demand_mw = min(min(day_profiles[day].net_demand_mw) for day in all_days)
    max_hourly_net_demand_mw = max(max(day_profiles[day].net_demand_mw) for day in all_days)
    cut_in_base_mw = float(int(min_hourly_net_demand_mw // 100) * 100)            # 12,600 MW (< 12,698 MW min)
    cut_in_top_mw  = float((int(max_hourly_net_demand_mw // 100) + 1) * 100)      # 21,600 MW (> 21,509 MW max)
    cut_in_span_mw = cut_in_top_mw - cut_in_base_mw                               #  9,000 MW active load swing
    cut_in_step_mw = cut_in_span_mw / FOUR_BIT_MASK                               #    600 MW per 4-bit step

    monthly_peak_demand_mw    = float(demand_table["MW"].max())
    monthly_average_demand_mw = float(demand_table["MW"].mean())
    sum_of_fuel_peaks_mw      = sum(fuel_peak_mw[fuel] for fuel in ("Coal", "Gas", "Hydro", "Solar", "CoGen", "Oil"))
    peak_day_demand_24h       = day_profiles[peak_day].gross_demand_mw

    def _capacity_weighted_operating_rate(generator_subset) -> float:
        weighted_cost_sum = sum(
            (
                generator.fuel_linear_rm_per_mwh
                + generator.variable_maintenance_rm_per_mwh
                + (generator.fuel_no_load_rm_per_hour + generator.labour_cost_rm_per_hour) / generator.max_power_mw
            ) * generator.max_power_mw
            for generator in generator_subset
        )
        return weighted_cost_sum / sum(generator.max_power_mw for generator in generator_subset)

    gso_fuel_operating_rates = (
        _capacity_weighted_operating_rate([generator for generator in generators if generator.fuel_type == "Coal"]),
        _capacity_weighted_operating_rate(
            sorted(
                [generator for generator in generators if generator.fuel_type == "Gas"],
                key=lambda generator: generator.fuel_linear_rm_per_mwh + generator.variable_maintenance_rm_per_mwh,
            )[:9]
        ),
        _capacity_weighted_operating_rate([generator for generator in generators if generator.fuel_type == "Water"]),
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
        hydro_daily_cap_mwh=18000.0,
        penalty_blackout_rm_per_mwh=50000.0,
        penalty_reserve_deficit_rm_per_mwh=10000.0,
        penalty_wasted_capacity_rm_per_mwh=50.0,
        penalty_overgeneration_rm_per_mwh=20000.0,
        penalty_hydro_excess_rm_per_mwh=2000.0,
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


def load_grid(mode: str = "gso") -> GridModel:
    if mode == "kazarlis": return _load_kazarlis_grid()
    if mode == "gso":      return _load_gso_grid()
    raise ValueError(f"Unknown mode '{mode}'. Use 'kazarlis' or 'gso'.")


# ===========================================================================
# 3. Direct 4-Bit Integer Mapping & Single Unified 2-Level Simulator
#    q_values[i] IS directly the 4-bit binary integer 0b0000..0b1111 (0..15).
# ===========================================================================
def format_binary_chromosome(q_values: Sequence[int]) -> str:
    """Format N 4-bit integers as space-separated binary words (e.g. '0000 1010 ...')."""
    return " ".join(f"{q_value:04b}" for q_value in q_values)


def cut_in_thresholds_from_integers(q_values: Sequence[int], grid: GridModel):
    """Map 4-bit integers q_i in 0b0000..0b1111 directly to cut-in thresholds D_cut,i (MW)."""
    base_mw, step_mw = grid.cut_in_base_mw, grid.cut_in_step_mw
    return [base_mw + step_mw * q_value for q_value in q_values]


def cut_in_thresholds_from_fractions(normalized_thresholds: Sequence[float], grid: GridModel):
    """Map continuous b_i in [0, 1] directly to cut-in thresholds D_cut,i (MW)."""
    base_mw, span_mw = grid.cut_in_base_mw, grid.cut_in_span_mw
    return [base_mw + span_mw * threshold for threshold in normalized_thresholds]


def simulate_day(
    cut_in_thresholds_mw: Sequence[float],
    grid: GridModel,
    day: Optional[str] = None,
    return_full_breakdown: bool = False,
):
    """
    Single unified Level-1 (Heaviside unit-step scheduling) + Level-2 (RM cost) engine:
      u_i(t)   = u( D_net(t) - D_cut,i ) in {0, 1}
      alpha(t) = clip( [D_net(t) - sum u_i P_min,i] / [sum u_i(P_max,i - P_min,i)], 0, 1 )
      G_i(t)   = u_i(t) * [ P_min,i + alpha(t)*(P_max,i - P_min,i) ],   S(t) = sum G_i(t)
      C_RM     = sum[Fuel + Startup + VOM*G + Labour*u] + Guardrail Penalties
    Returns scalar float RM/day when return_full_breakdown=False, or detailed dict when True.
    """
    if day is None:
        day = grid.peak_day
    net_demand_24h     = grid.day_profiles[day].net_demand_mw
    generators         = grid.generators
    num_generators     = grid.num_generators
    reserve_multiplier = 1.0 + SPINNING_RESERVE_FRACTION

    fuel_cost_rm = startup_cost_rm = maintenance_cost_rm = labour_cost_rm = 0.0
    unmet_demand_mwh = reserve_deficit_mwh = wasted_capacity_mwh = overgeneration_spill_mwh = 0.0
    coal_energy_mwh = gas_energy_mwh = hydro_energy_mwh = 0.0

    if grid.initial_online_states is not None:
        previous_hour_online = [bool(state) for state in grid.initial_online_states]
    else:
        previous_hour_online = [net_demand_24h[0] >= threshold_mw - 1e-12 for threshold_mw in cut_in_thresholds_mw]

    if return_full_breakdown:
        commitment_matrix, dispatch_matrix = [], []
        hourly_supply_mw, hourly_online_capacity_mw, hourly_alpha = [], [], []
        hourly_coal_mw  = [0.0] * HOURS_PER_DAY
        hourly_gas_mw   = [0.0] * HOURS_PER_DAY
        hourly_hydro_mw = [0.0] * HOURS_PER_DAY
        generator_uptime_hours = [0] * num_generators

    for hour in range(HOURS_PER_DAY):
        net_demand_mw        = net_demand_24h[hour]
        required_capacity_mw = reserve_multiplier * net_demand_mw
        current_hour_online  = [net_demand_mw >= threshold_mw - 1e-12 for threshold_mw in cut_in_thresholds_mw]

        online_min_power_sum_mw = 0.0
        online_max_power_sum_mw = 0.0
        for generator_index in range(num_generators):
            if current_hour_online[generator_index]:
                online_min_power_sum_mw += generators[generator_index].min_power_mw
                online_max_power_sum_mw += generators[generator_index].max_power_mw

        dispatchable_headroom_mw = online_max_power_sum_mw - online_min_power_sum_mw
        if dispatchable_headroom_mw > 1e-9:
            alpha = (net_demand_mw - online_min_power_sum_mw) / dispatchable_headroom_mw
        else:
            alpha = 0.0
        if alpha < 0.0:   alpha = 0.0
        elif alpha > 1.0: alpha = 1.0

        total_supply_mw = 0.0
        if return_full_breakdown:
            hourly_generator_dispatch_mw = [0.0] * num_generators

        for generator_index in range(num_generators):
            if current_hour_online[generator_index]:
                generator = generators[generator_index]
                generator_output_mw = generator.min_power_mw + alpha * (generator.max_power_mw - generator.min_power_mw)
                total_supply_mw += generator_output_mw
                fuel_cost_rm += (
                    generator.fuel_no_load_rm_per_hour
                    + generator.fuel_linear_rm_per_mwh * generator_output_mw
                    + generator.fuel_quadratic_rm_per_mw2_hour * generator_output_mw * generator_output_mw
                )
                maintenance_cost_rm += generator.variable_maintenance_rm_per_mwh * generator_output_mw
                labour_cost_rm      += generator.labour_cost_rm_per_hour
                if not previous_hour_online[generator_index]:
                    startup_cost_rm += generator.startup_cost_rm
                if generator.fuel_type == "Water":
                    hydro_energy_mwh += generator_output_mw
                    if return_full_breakdown: hourly_hydro_mw[hour] += generator_output_mw
                elif return_full_breakdown:
                    if generator.fuel_type == "Coal":
                        coal_energy_mwh      += generator_output_mw
                        hourly_coal_mw[hour] += generator_output_mw
                    else:
                        gas_energy_mwh      += generator_output_mw
                        hourly_gas_mw[hour] += generator_output_mw
                if return_full_breakdown:
                    hourly_generator_dispatch_mw[generator_index] = generator_output_mw
                    generator_uptime_hours[generator_index] += 1

        previous_hour_online = current_hour_online

        if total_supply_mw < net_demand_mw:
            unmet_demand_mwh += net_demand_mw - total_supply_mw
        elif total_supply_mw > net_demand_mw:
            overgeneration_spill_mwh += total_supply_mw - net_demand_mw

        if online_max_power_sum_mw < required_capacity_mw:
            reserve_deficit_mwh += required_capacity_mw - online_max_power_sum_mw
        else:
            wasted_capacity_mwh += online_max_power_sum_mw - required_capacity_mw

        if return_full_breakdown:
            commitment_matrix.append([1 if is_online else 0 for is_online in current_hour_online])
            dispatch_matrix.append(hourly_generator_dispatch_mw)
            hourly_supply_mw.append(total_supply_mw)
            hourly_online_capacity_mw.append(online_max_power_sum_mw)
            hourly_alpha.append(alpha)

    hydro_cap_mwh     = grid.hydro_daily_cap_mwh
    hydro_excess_mwh  = (hydro_energy_mwh - hydro_cap_mwh) if (hydro_cap_mwh is not None and hydro_energy_mwh > hydro_cap_mwh) else 0.0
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
        "feasible": (unmet_demand_mwh <= 1e-6 and reserve_deficit_mwh <= 1e-6 and overgeneration_spill_mwh <= 1e-6),
        "zero_blackout": (unmet_demand_mwh <= 1e-6),
        "commitment_matrix": commitment_matrix,
        "dispatch_matrix": dispatch_matrix,
        "hourly_supply_mw": hourly_supply_mw,
        "hourly_online_capacity_mw": hourly_online_capacity_mw,
        "hourly_alpha": hourly_alpha,
    }


def evaluate_integer_chromosome_rm(q_values: Sequence[int], grid: GridModel) -> float:
    """Fast training fitness evaluation directly from 4-bit int array q[0..N-1]."""
    cut_in_thresholds_mw = cut_in_thresholds_from_integers(q_values, grid)
    total_training_cost  = sum(simulate_day(cut_in_thresholds_mw, grid, day=day) for day in grid.training_days)
    return total_training_cost / float(len(grid.training_days))


def evaluate_fraction_thresholds_rm(normalized_thresholds: Sequence[float], grid: GridModel) -> float:
    """Training fitness evaluation from continuous float vector b[0..N-1] (for manual sweeps)."""
    cut_in_thresholds_mw = cut_in_thresholds_from_fractions(normalized_thresholds, grid)
    total_training_cost  = sum(simulate_day(cut_in_thresholds_mw, grid, day=day) for day in grid.training_days)
    return total_training_cost / float(len(grid.training_days))


def evaluate_all_days_rm(cut_in_thresholds_mw: Sequence[float], grid: GridModel) -> Dict[str, object]:
    daily_results = [
        simulate_day(cut_in_thresholds_mw, grid, day=day, return_full_breakdown=True)
        for day in grid.all_days
    ]
    num_days = float(len(daily_results))
    return {
        "per_day": daily_results,
        "mean_total_rm": sum(result["total_rm"] for result in daily_results) / num_days,
        "mean_operating_rm": sum(result["operating_rm"] for result in daily_results) / num_days,
        "mean_wasted_capacity_mwh": sum(result["wasted_capacity_mwh"] for result in daily_results) / num_days,
        "zero_blackout_days": sum(1 for result in daily_results if result["zero_blackout"]),
        "strict_feasible_days": sum(1 for result in daily_results if result["feasible"]),
    }


def actual_gso_operating_cost_rm(grid: GridModel, day: Optional[str] = None) -> Optional[Dict[str, float]]:
    if not grid.has_real_gso_data or grid.gso_fuel_operating_rates is None:
        return None
    day_profile = grid.day_profiles[grid.peak_day if day is None else day]
    coal_rate_rm_per_mwh, gas_rate_rm_per_mwh, hydro_rate_rm_per_mwh = grid.gso_fuel_operating_rates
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
