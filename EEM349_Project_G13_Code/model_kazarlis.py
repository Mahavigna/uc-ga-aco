"""
model_kazarlis.py — Mode A Data Loader: 10-Unit Kazarlis (1996) + District X (Plain C-Style Python)
Pure academic benchmark data (ZERO pandas, ZERO real GSO CSV logic).
  - Generator fleet : Kazarlis et al. (1996) [Vaisakh & Srinivas 2011 Table 2; Sarjiya et al. 2015 Tables II-III]
  - O&M / Labour    : Malaysian ST/TNB thermal O&M proxies (https://www.st.gov.my/)
  - 4-bit window    : D_cut,i = 0 + 100 * q_i  in [0, 1500] MW  (40-bit search space, 2^40 = 1.10e12)
"""

from uc_model import HOURS_PER_DAY, EXCHANGE_RATE_RM_PER_USD, DayProfile, Generator, GridModel


# ===========================================================================
# Mode A Global Data Tables (Kazarlis 1996 10-Unit System + District X)
# ===========================================================================
KAZARLIS_HOURLY_DEMAND_MW = (
    700.0,  750.0,  850.0,  950.0, 1000.0, 1100.0, 1150.0, 1200.0,
    1300.0, 1400.0, 1450.0, 1500.0, 1400.0, 1300.0, 1200.0, 1050.0,
    1000.0, 1100.0, 1200.0, 1400.0, 1300.0, 1100.0,  900.0,  800.0,
)

DISTRICT_X_SECTOR_PEAKS_MW = {
    "Residential": 620.0,
    "Commercial":  560.0,
    "Industrial":  575.0,
}

# Tuple columns:
#   (station_name, fuel_type, generator_class, min_power_mw, max_power_mw, fuel_no_load_rm_per_hour, fuel_linear_rm_per_mwh, fuel_quadratic_rm_per_mw2_hour, variable_maintenance_rm_per_mwh, labour_cost_rm_per_hour, startup_cost_rm)
KAZARLIS_GENERATOR_TABLE = (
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
)

KAZARLIS_INITIAL_ONLINE_STATES     = (1, 1, 0, 0, 0, 0, 0, 0, 0, 0)
KAZARLIS_CUT_IN_BASE_MW            = 0.0
KAZARLIS_CUT_IN_STEP_MW            = 100.0
KAZARLIS_CUT_IN_SPAN_MW            = 1500.0
KAZARLIS_PENALTY_BLACKOUT          = 5000.0
KAZARLIS_PENALTY_RESERVE_DEFICIT   = 1500.0
KAZARLIS_PENALTY_WASTED_CAPACITY   = 25.0
KAZARLIS_PENALTY_OVERGENERATION    = 2000.0
KAZARLIS_PENALTY_HYDRO_EXCESS      = 0.0


def load_kazarlis_grid():
    """Build and return the 10-unit Kazarlis (1996) + District X GridModel."""
    generator_list = []
    total_installed_capacity_mw = 0.0
    for row in KAZARLIS_GENERATOR_TABLE:
        generator = Generator(*row)
        generator_list.append(generator)
        total_installed_capacity_mw += generator.max_power_mw
    generators = tuple(generator_list)

    peak_demand_mw = max(KAZARLIS_HOURLY_DEMAND_MW)
    average_demand_mw = sum(KAZARLIS_HOURLY_DEMAND_MW) / float(HOURS_PER_DAY)
    zero_profile_24h = (0.0,) * HOURS_PER_DAY

    day_profile = DayProfile(
        "District-X",
        KAZARLIS_HOURLY_DEMAND_MW,
        zero_profile_24h,
        KAZARLIS_HOURLY_DEMAND_MW,
        zero_profile_24h,
        zero_profile_24h,
        zero_profile_24h,
    )

    return GridModel(
        mode="kazarlis",
        file_prefix="kazarlis_",
        title="Academic Benchmark — 10-Unit Kazarlis (1996) + District X",
        generators=generators,
        initial_online_states=KAZARLIS_INITIAL_ONLINE_STATES,
        total_dispatchable_mw=total_installed_capacity_mw,
        solar_capacity_mw=0.0,
        solar_station_count=0,
        cut_in_base_mw=KAZARLIS_CUT_IN_BASE_MW,
        cut_in_step_mw=KAZARLIS_CUT_IN_STEP_MW,
        cut_in_span_mw=KAZARLIS_CUT_IN_SPAN_MW,
        hydro_daily_cap_mwh=None,
        penalty_blackout_rm_per_mwh=KAZARLIS_PENALTY_BLACKOUT,
        penalty_reserve_deficit_rm_per_mwh=KAZARLIS_PENALTY_RESERVE_DEFICIT,
        penalty_wasted_capacity_rm_per_mwh=KAZARLIS_PENALTY_WASTED_CAPACITY,
        penalty_overgeneration_rm_per_mwh=KAZARLIS_PENALTY_OVERGENERATION,
        penalty_hydro_excess_rm_per_mwh=KAZARLIS_PENALTY_HYDRO_EXCESS,
        all_days=("District-X",),
        day_profiles={"District-X": day_profile},
        peak_day="District-X",
        low_day="District-X",
        training_days=("District-X",),
        has_real_gso_data=False,
        gso_fuel_operating_rates=None,
        grid_statistics={
            "sector_peak_demand_mw": dict(DISTRICT_X_SECTOR_PEAKS_MW),
            "peak_demand_mw": peak_demand_mw,
            "average_demand_mw": average_demand_mw,
            "diversity_factor": sum(DISTRICT_X_SECTOR_PEAKS_MW.values()) / peak_demand_mw,
            "load_factor": average_demand_mw / peak_demand_mw,
            "utilization_factor": peak_demand_mw / total_installed_capacity_mw,
            "reserve_margin": (total_installed_capacity_mw - peak_demand_mw) / peak_demand_mw,
        },
    )
