"""
main.py — ONE-SHOT Execution Entry Point (EEM349 Mini Project: GA vs. ACO Unit Commitment)

Clean 5-File Separation of Concerns (C++-style typed structs, zero cross-entanglement):
  - uc_model.py   : GridModel / Generator structs, 3 real GSO CSVs + Kazarlis, 4-bit int simulator
  - algorithms.py : C #define-style globals (POP_SIZE=100, EPOCHS=50, GA_KILL_FRAC=0.80, ACO_ELITE_FRAC=0.20)
  - sweep.py      : Manual baseline scenarios, audit, multi-seed & parameter sweeps + CSV export
  - plots.py      : Pure plotting API (one function per figure, 0 local imports)
  - main.py       : One-shot mode selector

Usage:
  python3 tnb_uc/main.py --mode kazarlis            # Full 50-seed academic benchmark + plots
  python3 tnb_uc/main.py --mode gso                 # Full 50-seed real Peninsular Malaysia grid + plots
  python3 tnb_uc/main.py --mode both                # Run BOTH modes end-to-end
  python3 tnb_uc/main.py --mode gso --seeds 1       # Fast 1-seed smoke test
  python3 tnb_uc/main.py --mode both --plot-only    # Re-render plots from saved CSVs only
"""

import argparse
import time

from algorithms import ACO_RHO, EPOCHS, GA_PMUT, POP_SIZE
from plots import plot_all
from sweep import print_grid_audit, run_multi_seed, run_param_sweeps, run_scenario_sweep
from uc_model import BASE_DIRECTORY, actual_gso_operating_cost_rm, load_grid


def run_mode(mode: str, n_seeds: int, plot_only: bool):
    t0 = time.perf_counter()
    grid = load_grid(mode)
    seeds = list(range(n_seeds))
    gso_pk = actual_gso_operating_cost_rm(grid, grid.peak_day) if grid.has_real_gso_data else None

    if not plot_only:
        print_grid_audit(grid)
        run_scenario_sweep(grid)
        cache = run_multi_seed(grid, seeds)
        run_param_sweeps(grid, seeds, default_cache=cache)

    print(f"\n=== GENERATING STANDALONE FIGURES ({mode.upper()}) ===")
    plot_all(grid, BASE_DIRECTORY, POP_SIZE, EPOCHS, GA_PMUT[mode], ACO_RHO[mode], gso_pk=gso_pk)
    print(f"\n[{mode.upper()}] Complete in {time.perf_counter() - t0:.2f} s.\n")


def main():
    ap = argparse.ArgumentParser(description="EEM349 One-Shot Runner: GA vs. ACO Generator Scheduling")
    ap.add_argument("--mode", choices=("kazarlis", "gso", "both"), default="both")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    modes = ("kazarlis", "gso") if args.mode == "both" else (args.mode,)
    for m in modes:
        run_mode(m, args.seeds, args.plot_only)


if __name__ == "__main__":
    main()
