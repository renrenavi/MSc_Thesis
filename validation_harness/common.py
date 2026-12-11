"""
common.py
---------
Shared helpers for the validation harness.

*** EVERYTHING IN THIS FOLDER RUNS ON SYNTHETIC DATA. ***
The scenarios are small, seeded, made-up test cases with known answers.
They test whether the algorithms work; they say nothing about Kathmandu.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import siting_problem  # noqa: E402
import validation as val  # noqa: E402
from nsga2 import NSGA2, run_robust  # noqa: E402

DATA_TYPE = "SYNTHETIC"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@contextmanager
def problem_config(**overrides):
    """Temporarily override siting_problem's module-level settings
    (K_MIN, K_MAX, SUITABILITY_PERCENTILE_FLOOR, ...). evaluate() and
    repair() read these at call time, so the whole experiment has to run
    inside the `with` block."""
    old = {k: getattr(siting_problem, k) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(siting_problem, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(siting_problem, k, v)


def square_grid(n_side, cell_m):
    """Cell centres of an n_side x n_side grid, origin at (0, 0)."""
    c = (np.arange(n_side) + 0.5) * cell_m
    gx, gy = np.meshgrid(c, c)
    return gx.ravel(), gy.ravel()


def gaussian_bumps(xs, ys, centres, sigma_m):
    field = np.zeros(len(xs))
    for cx, cy in centres:
        field += np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma_m ** 2))
    return field


def callbacks(problem):
    def evaluate_fn(ind):
        return siting_problem.evaluate(ind, problem)

    def repair_fn(ind, rng):
        return siting_problem.repair(ind, rng, problem)

    return evaluate_fn, repair_fn


def init_kwargs(problem):
    """Pass the problem's random initialiser to NSGA-II when the code has
    one. (The code as it stood on 2026-10-12 had none, and the harness was
    first run against that version to get the "before" numbers.)"""
    if hasattr(siting_problem, "random_individual"):
        return {"init_fn": lambda rng: siting_problem.random_individual(rng, problem)}
    return {}


def run_single(problem, seed, pop_size, n_generations):
    evaluate_fn, repair_fn = callbacks(problem)
    opt = NSGA2(n_genes=len(problem["elig_idx"]), evaluate_fn=evaluate_fn,
                repair_fn=repair_fn, pop_size=pop_size, seed=seed,
                **init_kwargs(problem))
    return opt.run(n_generations=n_generations, verbose=False)


def run_merged(problem, seed, pop_size, n_generations):
    """run_robust(): one unseeded run plus one run seeded with the greedy
    solution and the exact coverage optimum, merged. This is what
    run_pipeline.py uses."""
    evaluate_fn, repair_fn = callbacks(problem)
    seeds = val.coverage_seeds(problem)
    return run_robust(len(problem["elig_idx"]), evaluate_fn, repair_fn,
                      heuristic_individual=seeds["individuals"],
                      pop_size=pop_size, n_generations=n_generations, seed=seed,
                      **init_kwargs(problem))


def front_cov_gini(result):
    """(coverage %, gini, individuals) of a result's Pareto front, sorted by coverage."""
    obj = result["pareto_objectives"]
    cov, gin = -obj[:, 0] * 100, obj[:, 1]
    order = np.argsort(cov)
    return cov[order], gin[order], [result["pareto_individuals"][i] for i in order]
