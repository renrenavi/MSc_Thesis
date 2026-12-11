"""
run_setup.py
------------
What the four runners have in common: the command-line options and the
loading of the siting layers, so that every runner treats "which data",
"which grid" and "how long to optimise" in exactly the same way.

    --data synthetic|real   synthetic placeholder layers (default) or the
                            real layers built by real_data.py
    --cell-size METRES      grid cell size (default 400)
    --final                 use the final optimiser budget (200 generations)
                            instead of the development budget (60)
    --out-dir FOLDER        default: outputs/ for synthetic data,
                            outputs/real_<cell size>m/ for real data
    --weights FILE          criterion weights from a JSON file (the expert
                            aggregate or a sensitivity case; see
                            fuzzy_ahp.use_weight_file). Default: the
                            placeholder comparisons.

Real-data runs carry the label "REAL data, PLACEHOLDER AHP weights" in
every output unless --weights names a file; the label then comes from that
file (e.g. "REAL data, EXPERT weights (E1 only, n=1)").
"""

import os
from types import SimpleNamespace

import numpy as np

import siting_problem
import synthetic_data


def add_arguments(parser):
    parser.add_argument("--data", choices=["synthetic", "real"], default="synthetic",
                        help="which siting layers to use (default: synthetic)")
    parser.add_argument("--cell-size", type=float, default=None,
                        help=f"grid cell size in metres (default: {siting_problem.GRID_CELL_SIZE_M:.0f})")
    parser.add_argument("--final", action="store_true",
                        help=f"final optimiser budget ({siting_problem.NSGA_GENERATIONS_FINAL} generations) "
                             f"instead of the development budget ({siting_problem.NSGA_GENERATIONS})")
    parser.add_argument("--grid-proxy-m", type=float, default=None,
                        help="grid-proximity proxy: maximum straight-line distance from a site to a substation, "
                             f"in metres (default: {siting_problem.GRID_PROXIMITY_PROXY_M:.0f})")
    parser.add_argument("--weights", default=None,
                        help="JSON file of criterion weights (expert aggregate or sensitivity case)")
    parser.add_argument("--out-dir", default=None,
                        help="where to write outputs (default: outputs for synthetic data, "
                             "outputs/real_<cell size>m for real data)")
    return parser


def _minmax(a):
    a = np.asarray(a, dtype=np.float64)
    rng = a.max() - a.min()
    return np.zeros_like(a) if rng <= 1e-12 else (a - a.min()) / rng


def prepare(args):
    """Apply the options and load the layers. Returns a namespace with:
    xs, ys, layers, use_real, data_type (for data files), label (for titles
    and messages), out_dir, pop_n / poi_n (min-max scaled demand inputs),
    demand(w_pop) and run_record (for the JSON summaries)."""
    if args.cell_size is not None:
        siting_problem.GRID_CELL_SIZE_M = float(args.cell_size)
    if args.final:
        siting_problem.NSGA_GENERATIONS = siting_problem.NSGA_GENERATIONS_FINAL
    if getattr(args, "grid_proxy_m", None) is not None:
        siting_problem.GRID_PROXIMITY_PROXY_M = float(args.grid_proxy_m)
    cell = siting_problem.GRID_CELL_SIZE_M
    use_real = args.data == "real"

    weights_label = None
    if getattr(args, "weights", None):
        import fuzzy_ahp
        weights_label = fuzzy_ahp.use_weight_file(args.weights)
    if use_real:
        import real_data
        print("    building the real layers from data/raw (one to two minutes: road centrality)...")
        xs, ys, layers = real_data.load_real_layers(cell)
        data_type = weights_label or real_data.DATA_TYPE
        label = data_type
        out_dir = args.out_dir or f"outputs/real_{cell:.0f}m"
        zones = f"{layers['n_zones']} municipalities of the three valley districts (OSM admin_level 7)"
        # every build_problem() call in this run uses the real zones
        siting_problem.DEFAULT_ZONE_ID, siting_problem.DEFAULT_N_ZONES = layers["zone_id"], layers["n_zones"]
    else:
        xs, ys, bbox_utm = synthetic_data.generate_candidate_sites(cell_size_m=cell)
        layers = synthetic_data.generate_synthetic_layers(xs, ys, bbox_utm)
        data_type = "SYNTHETIC" + (f"; weights: {weights_label}" if weights_label else "")
        label = "SYNTHETIC placeholder data"
        out_dir = args.out_dir or "outputs"
        zones = "4x4 box grid (stand-in)"
    os.makedirs(out_dir, exist_ok=True)

    pop_n, poi_n = _minmax(layers["population_raw"]), _minmax(layers["poi_raw"])

    def demand(w_pop=None):
        w = siting_problem.DEMAND_WEIGHT_POPULATION if w_pop is None else w_pop
        return w * pop_n + (1 - w) * poi_n

    run_record = {
        "data_type": data_type,
        "grid_cell_size_m": float(cell),
        "equity_zones": zones,
        "demand_weighting": siting_problem.demand_weighting_record(),
        "grid_proximity_proxy": {"max_distance_m": float(siting_problem.GRID_PROXIMITY_PROXY_M),
                                 "distance": "straight line from the cell centre to the nearest substation",
                                 "status": "proxy for grid-connection feasibility, not a network model"},
        "optimiser_budget": {"setting": "final" if args.final else "development",
                             "pop_size": siting_problem.NSGA_POP_SIZE,
                             "n_generations": siting_problem.NSGA_GENERATIONS},
    }
    if not use_real:
        note = "SYNTHETIC placeholder siting layers -- not real Kathmandu Valley measurements"
    elif weights_label:
        note = f"{weights_label} -- provisional until all expert forms are in"
    else:
        note = "REAL siting layers, but PLACEHOLDER Fuzzy AHP weights -- not a finding"
    run_record["weights"] = {"file": getattr(args, "weights", None), "label": weights_label or "placeholder"}
    return SimpleNamespace(xs=xs, ys=ys, layers=layers, use_real=use_real, data_type=data_type, label=label,
                           note=note,
                           out_dir=out_dir, pop_n=pop_n, poi_n=poi_n, demand=demand, run_record=run_record,
                           final=bool(args.final))
