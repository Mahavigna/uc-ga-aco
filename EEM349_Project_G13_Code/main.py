"""
main.py — ONE-SHOT Execution Entry Point (EEM349 Mini Project: GA vs. ACO Unit Commitment)

Clean Flat Separation of Concerns (Plain C-Style Python, Strictly Acyclic Imports):
  - uc_model.py       : Shared structs (Generator, DayProfile, GridModel) + Level 1 & Level 2 equations
  - model_kazarlis.py : Mode A data loader (10-unit Kazarlis 1996 + District X)
  - model_gso.py      : Mode B data loader (33 real Peninsular Malaysia TAAC/GSO stations + RP4 tariffs)
  - algorithms.py     : C #define-style globals + Random, GA, and ACO on direct 4-bit integer bitmasks
  - sweep.py          : Manual baseline scenarios, audit, multi-seed & parameter sweeps + CSV export
  - plots.py          : Pure plotting API (one function per figure, 0 local imports)
  - main.py           : One-shot mode selector

Usage:
  python3 EEM349_Project_G13_Code/main.py --mode kazarlis            # Full 50-seed academic benchmark + plots
  python3 EEM349_Project_G13_Code/main.py --mode gso                 # Full 50-seed real Peninsular Malaysia grid + plots
  python3 EEM349_Project_G13_Code/main.py --mode both                # Run BOTH modes end-to-end
  python3 EEM349_Project_G13_Code/main.py --mode gso --seeds 1       # Fast 1-seed smoke test
  python3 EEM349_Project_G13_Code/main.py --mode both --plot-only    # Re-render plots from saved CSVs only
"""

import argparse
import time

from algorithms import ACO_RHO, EPOCHS, GA_PMUT, POP_SIZE
from model_gso import actual_gso_operating_cost_rm, load_gso_grid
from model_kazarlis import load_kazarlis_grid
from plots import plot_all
from sweep import print_grid_audit, run_multi_seed, run_param_sweeps, run_scenario_sweep
from uc_model import BASE_DIRECTORY


def run_mode(mode, num_seeds, plot_only):
    start_time = time.perf_counter()

    if mode == "kazarlis":
        grid = load_kazarlis_grid()
    elif mode == "gso":
        grid = load_gso_grid()
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'kazarlis' or 'gso'.")

    seeds = list(range(num_seeds))
    if grid.has_real_gso_data:
        gso_peak_actual = actual_gso_operating_cost_rm(grid, grid.peak_day)
    else:
        gso_peak_actual = None

    if not plot_only:
        print_grid_audit(grid)
        run_scenario_sweep(grid)
        default_cache = run_multi_seed(grid, seeds)
        run_param_sweeps(grid, seeds, default_cache=default_cache)

    print(f"\n=== GENERATING STANDALONE FIGURES ({mode.upper()}) ===")
    plot_all(grid, BASE_DIRECTORY, POP_SIZE, EPOCHS, GA_PMUT[mode], ACO_RHO[mode], gso_pk=gso_peak_actual)
    elapsed = time.perf_counter() - start_time
    print(f"\n[{mode.upper()}] Complete in {elapsed:.2f} s.\n")


def main():
    parser = argparse.ArgumentParser(description="EEM349 One-Shot Runner: GA vs. ACO Generator Scheduling")
    parser.add_argument("--mode", choices=("kazarlis", "gso", "both"), default="both")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.mode == "both":
        modes = ("kazarlis", "gso")
    else:
        modes = (args.mode,)

    for mode in modes:
        run_mode(mode, args.seeds, args.plot_only)


if __name__ == "__main__":
    main()
