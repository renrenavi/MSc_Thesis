"""
scenario_c_bass.py  (SYNTHETIC)
-------------------------------
Pass criterion (c): if a curve is generated from known Bass parameters
p, q, m, does bass_diffusion.fit_direct() get those parameters back?

Noise-free cases (these decide pass/fail; each parameter must be
recovered to within 10%):
  long          19 yearly points, the curve nearly saturates
  sparse_early  6 points at the same times as the real Nepal series
                (t = 0, 1, 2, 2.33, 3, 4 years), i.e. only the early rise
  sparse_early_2, sparse_early_3   same 6 times, different true parameters

For information only (does not affect pass/fail):
  noisy         sparse_early with 5% multiplicative noise, 30 seeds. Shows
                how far the estimates and the 2030/2035 growth factors move
                when the data are slightly imperfect.
  literature_prior   p and q fixed at their true values, only m fitted.
"""

import numpy as np

import common  # noqa: F401  (puts src/ on the path)
import bass_diffusion as bd

T0 = 2022
SPARSE_T = [0, 1, 2, 2.33, 3, 4]
LONG_T = list(range(0, 19))
CASES = [
    dict(name="long", t=LONG_T, p=0.02, q=0.40, m=300000.0),
    dict(name="sparse_early", t=SPARSE_T, p=0.02, q=0.40, m=300000.0),
    dict(name="sparse_early_2", t=SPARSE_T, p=0.005, q=0.60, m=500000.0),
    dict(name="sparse_early_3", t=SPARSE_T, p=0.03, q=0.25, m=150000.0),
]
NOISE_SD = 0.05
NOISE_SEEDS = range(30)
TOLERANCE = 0.10


def _series(t, p, q, m, noise_rng=None):
    y = bd.cumulative_adoption(np.array(t, dtype=float), p, q, m)
    if noise_rng is not None:
        y = y * np.exp(noise_rng.normal(0, NOISE_SD, size=len(y)))
    return [(T0 + ti, float(yi), "synthetic") for ti, yi in zip(t, y)]


def _rel_err(est, true):
    return float(abs(est - true) / abs(true))


def run():
    out = {"data_type": "SYNTHETIC", "tolerance": TOLERANCE, "noise_free": [], "pass": True}
    for c in CASES:
        fit = bd.fit_direct(data=_series(c["t"], c["p"], c["q"], c["m"]), t0=T0)
        row = dict(name=c["name"], n_points=len(c["t"]), true=dict(p=c["p"], q=c["q"], m=c["m"]))
        if "error" in fit:
            row.update(error=fit["error"], within_tolerance=False)
        else:
            errs = {k: _rel_err(fit[k], c[k]) for k in ("p", "q", "m")}
            row.update(fitted={k: float(fit[k]) for k in ("p", "q", "m")}, rel_error=errs,
                       r2=float(fit["r2"]), within_tolerance=bool(max(errs.values()) <= TOLERANCE))
        out["noise_free"].append(row)
        out["pass"] = out["pass"] and row["within_tolerance"]
        e = row.get("rel_error", {})
        print(f"  (c) {c['name']:15s} ({len(c['t']):2d} pts): rel. error p {e.get('p', float('nan')):.2%}, "
              f"q {e.get('q', float('nan')):.2%}, m {e.get('m', float('nan')):.2%}  "
              f"-> {'ok' if row['within_tolerance'] else 'OUTSIDE 10%'}")
    out["criterion"] = "every noise-free case: p, q and m each recovered to within 10%"

    # --- information only: 5% noise on the sparse early series ---
    c = CASES[1]
    true = dict(p=c["p"], q=c["q"], m=c["m"])
    errs = {k: [] for k in ("p", "q", "m", "growth_2030", "growth_2035")}
    for s in NOISE_SEEDS:
        fit = bd.fit_direct(data=_series(c["t"], c["p"], c["q"], c["m"], np.random.default_rng(s)), t0=T0)
        if "error" in fit:
            continue
        for k in ("p", "q", "m"):
            errs[k].append(_rel_err(fit[k], c[k]))
        for year in (2030, 2035):
            errs[f"growth_{year}"].append(_rel_err(bd.growth_factor(fit, 2024, year, t0=T0),
                                                   bd.growth_factor(true, 2024, year, t0=T0)))
    out["noisy_information_only"] = dict(
        base_case=c["name"], noise_sd=NOISE_SD, n_seeds=len(list(NOISE_SEEDS)), n_fitted=len(errs["p"]),
        median_rel_error={k: float(np.median(v)) for k, v in errs.items()},
        p90_rel_error={k: float(np.percentile(v, 90)) for k, v in errs.items()})
    n = out["noisy_information_only"]
    print(f"  (c) noisy (5%, {n['n_fitted']} fits, info only): median rel. error "
          f"p {n['median_rel_error']['p']:.0%}, q {n['median_rel_error']['q']:.0%}, "
          f"m {n['median_rel_error']['m']:.0%}, 2035 growth factor {n['median_rel_error']['growth_2035']:.0%}")

    # --- information only: literature prior with the true p, q ---
    lit = bd.literature_prior(data=_series(c["t"], c["p"], c["q"], c["m"]), t0=T0,
                              p_lit=c["p"], q_lit=c["q"])
    out["literature_prior_information_only"] = dict(
        true_m=c["m"], fitted_m=float(lit["m"]), rel_error_m=_rel_err(lit["m"], c["m"]))
    return out
