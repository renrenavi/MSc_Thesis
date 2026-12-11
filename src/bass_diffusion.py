"""
bass_diffusion.py
------------------
Phase 4: temporal demand projection via the Bass (1969) diffusion model,
per thesis Section 14 (citing Massiani & Gohs, 2015 for the choice of
coefficients) and Objective 4 (project demand to 2030/2035, assess how
optimal placements shift across planning horizons).

    F(t) = (1 - e^-(p+q)t) / (1 + (q/p) e^-(p+q)t)      cumulative adoption fraction
    N(t) = m * F(t)                                       cumulative adopters
    n(t) = dN/dt                                          new adopters per unit time

p = coefficient of innovation, q = coefficient of imitation, m = market
potential (eventual total adopters).

----------------------------------------------------------------------
DATA PROVENANCE -- read before citing any number from this module
----------------------------------------------------------------------
`NEPAL_EV_CUMULATIVE` below is a REAL, but reconstructed and only
partially-verified, cumulative EV registration series for Nepal. It was
built by cross-referencing three independent secondary sources found via
web search (this sandbox cannot reach Nepal government portals directly,
so DoTM's own bulletins were not read first-hand):

  - evnewsnepal.com "EV Statistics Nepal 2026": annual (not cumulative)
    new EV registrations for FY2022/23 (5,765), FY2023/24 (11,280), and
    FY2024/25 (18,500); FY2025/26 (25,000) is explicitly labelled by
    that source as a trend-based ESTIMATE, not an actual.
  - Nepal Purbadhar (nepalinfrastructure.com), Nov 2024: a snapshot
    cumulative total of 26,463 EVs registered to date, broken down by
    type (two-wheelers 13,373 / three-wheelers 8,629 / four-wheelers
    ~4,539) -- this breakdown is what confirms the series below covers
    ALL EV types combined, not just cars.
  - Meroauto, citing Nepal's National Transport Policy 2083: a
    cumulative total of 63,280 EVs registered by the end of FY2025/26.

Chaining the first source's annual increments backward and forward from
the Nov-2024 snapshot reproduces the Meroauto end-of-FY2025/26 total to
within about 1%, which is why these are treated as one consistent
series below rather than discarded -- but the FY2021/22-and-earlier
cumulative base (3,251) is BACK-CALCULATED to make that chain close, not
directly sourced, and the FY2025/26 endpoint is still partly an
estimate. A fourth source (an ITF-OECD conference slide deck) was
found and discarded: its chart-derived numbers were internally
inconsistent (a "cumulative" series that decreases year over year),
almost certainly a mis-read of a graph image rather than real data --
a reminder that automated extraction from charts (as opposed to text
tables) is unreliable and shouldn't be trusted uncritically.

Before this goes in the thesis: get the authoritative year-by-year
figures directly from DoTM's own published bulletins and replace
`NEPAL_EV_CUMULATIVE` with those. Everything below the data block --
the fitting, the literature-coefficient alternative, and the projection
-- is real, working methodology that doesn't change either way.
"""

import numpy as np
from scipy.optimize import curve_fit

# (fiscal_year_end_calendar_year, cumulative_EV_registrations, confidence)
# confidence: "sourced" = read directly off a cited source; "reconciled"
# = derived by chaining sourced increments; "estimate" = the source
# itself flags it as projected/estimated, not an actual.
NEPAL_EV_CUMULATIVE = [
    (2022, 3251, "reconciled"),     # implied base, end FY2021/22
    (2023, 9016, "reconciled"),     # end FY2022/23
    (2024, 20296, "reconciled"),    # end FY2023/24
    (2024.33, 26463, "sourced"),    # Nov 2024 snapshot (~4mo into FY2024/25)
    (2025, 38796, "reconciled"),    # end FY2024/25
    (2026, 63280, "estimate"),      # end FY2025/26 (source's own figure is partly an estimate)
]

T0 = 2022  # t=0 reference year for the fits below


def cumulative_adoption(t, p, q, m):
    """F(t) * m -- cumulative adopters at time t (years since T0)."""
    t = np.asarray(t, dtype=np.float64)
    exp_term = np.exp(-(p + q) * t)
    F = (1 - exp_term) / (1 + (q / p) * exp_term)
    return m * F


def adoption_rate(t, p, q, m):
    """dN/dt -- new adopters per year at time t."""
    t = np.asarray(t, dtype=np.float64)
    exp_term = np.exp(-(p + q) * t)
    numerator = (p + q) ** 2 * exp_term
    denominator = p * (1 + (q / p) * exp_term) ** 2
    return m * numerator / denominator


def fit_direct(data=NEPAL_EV_CUMULATIVE, t0=T0):
    """
    Fit p, q, m directly to the (sparse, partly-reconciled) Nepal series
    via nonlinear least squares. With only ~6 points and 3 free
    parameters this is weakly constrained -- reported alongside the
    literature-transferred alternative below precisely because of that,
    matching the caveat already in the thesis's Limitations section.
    """
    t = np.array([d[0] - t0 for d in data])
    y = np.array([d[1] for d in data], dtype=np.float64)
    m_guess = y[-1] * 3  # market potential should exceed the largest observed count
    p0 = [0.02, 0.4, m_guess]
    bounds = ([1e-5, 1e-3, y[-1]], [0.5, 3.0, y[-1] * 50])
    try:
        popt, pcov = curve_fit(cumulative_adoption, t, y, p0=p0, bounds=bounds, maxfev=20000)
        y_pred = cumulative_adoption(t, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return dict(p=popt[0], q=popt[1], m=popt[2], r2=r2, n_points=len(data), method="direct_fit")
    except RuntimeError as e:
        return dict(error=str(e), method="direct_fit")


def literature_prior(data=NEPAL_EV_CUMULATIVE, t0=T0, p_lit=0.02, q_lit=0.4,
                      m_multiplier=6.0):
    """
    Alternative to fit_direct(): fix p, q at literature-transferred
    values (Becker et al., 2009, as summarised in Massiani & Gohs, 2015
    -- the thesis's own cited source: p in {0.01, 0.02, 0.025}, q = 0.4;
    the mid-range p=0.02 is used here) rather than estimating them from
    six noisy domestic points, and calibrate only the market potential m
    by least squares against the real data. This is the more defensible
    approach given how sparse the domestic series is -- and is exactly
    the workaround Massiani & Gohs themselves recommend when a market's
    own history is too short to estimate p and q reliably.
    """
    t = np.array([d[0] - t0 for d in data])
    y = np.array([d[1] for d in data], dtype=np.float64)

    def model_m_only(t, m):
        return cumulative_adoption(t, p_lit, q_lit, m)

    m_guess = y[-1] * m_multiplier
    popt, _ = curve_fit(model_m_only, t, y, p0=[m_guess], bounds=([y[-1]], [y[-1] * 50]))
    y_pred = model_m_only(t, *popt)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return dict(p=p_lit, q=q_lit, m=popt[0], r2=r2, n_points=len(data),
                method="literature_prior (Becker et al. 2009 via Massiani & Gohs 2015)")


# Innovation coefficients reported for EVs by Becker et al. (2009), as
# summarised in Massiani & Gohs (2015); q = 0.4 throughout. The middle
# value is the primary projection, the outer two bound the reported range.
LITERATURE_P_VALUES = (0.01, 0.02, 0.025)
LITERATURE_P_PRIMARY = 0.02


def literature_prior_range(data=NEPAL_EV_CUMULATIVE, t0=T0, q_lit=0.4):
    """literature_prior() for each literature value of p. Returns a list of
    fits, in the order of LITERATURE_P_VALUES."""
    return [literature_prior(data=data, t0=t0, p_lit=p, q_lit=q_lit) for p in LITERATURE_P_VALUES]


def growth_factor_range(base_year, target_year, data=NEPAL_EV_CUMULATIVE, t0=T0):
    """
    Projected growth in cumulative adoption between two years, reported as
    a range rather than one number:
      primary        literature prior with p = LITERATURE_P_PRIMARY
      low, high      smallest / largest value over LITERATURE_P_VALUES
      direct_fit     p, q, m all fitted to the data; comparison only (with
                     six early points it is not reliable: 5% noise moves
                     the 2035 figure by about 70%, see
                     validation_harness/scenario_c_bass.py)
    """
    fits = literature_prior_range(data=data, t0=t0)
    by_p = {f["p"]: float(growth_factor(f, base_year, target_year, t0=t0)) for f in fits}
    direct = fit_direct(data=data, t0=t0)
    return dict(primary=by_p[LITERATURE_P_PRIMARY], low=min(by_p.values()), high=max(by_p.values()),
                by_literature_p={str(p): g for p, g in by_p.items()},
                direct_fit_comparison=(float(growth_factor(direct, base_year, target_year, t0=t0))
                                       if "error" not in direct else None))


# ----------------------------------------------------------------------
# Scope since 2026-10-13: four-wheeled EVs (cars, taxis, jeeps/vans,
# microbuses, buses). Two- and three-wheelers are out of scope.
#
# Only ONE sourced figure for the four-wheeler stock has been found, so no
# series can be fitted to four-wheelers. The projection therefore stays
# the literature-prior Bass curve (p and q from the literature, t = 0 in
# T0), and this one figure only fixes its scale m.
#
# Note what that means for the growth factor used in Phase 4: with p and q
# fixed, N(target) / N(base) does not depend on m, so it is the same
# number whichever stock figure, or whichever vehicle class, sets the
# scale. It depends only on p, q and the start year T0.
#
# Source: ISET-Nepal (2024), "Electric Mobility in Nepal", Table 1 "Number
# of ICEs and EVs in 2023", which cites DoTM (2024):
#   car/jeep/van: 500 (taxi) + 12,071 (cars); microbus/jeep/van: 2,032;
#   bus: 102.
# https://isetnepal.org.np/wp-content/uploads/2024/11/Electric-Mobility_compressed.pdf
# (opened 2026-10-13, PDF page 15). The table does not say whether "2023"
# is a calendar year or a fiscal-year end; it is treated as year 2023.
# The same table gives 100,278 EVs of all types, about four times the
# all-EV series above reaches by late 2024: the two do not agree, which is
# one more reason NEPAL_EV_CUMULATIVE must be replaced by DoTM figures.
NEPAL_EV_FOUR_WHEELER_STOCK = {
    "year": 2023,
    "taxis": 500, "cars": 12071, "microbus_jeep_van": 2032, "buses": 102,
    "source": "ISET-Nepal (2024), Electric Mobility in Nepal, Table 1, citing DoTM (2024)",
}


def four_wheeler_stock():
    s = NEPAL_EV_FOUR_WHEELER_STOCK
    return s["taxis"] + s["cars"] + s["microbus_jeep_van"] + s["buses"]


def four_wheeler_projection(years=(2024, 2030, 2035), t0=T0, q_lit=0.4):
    """Literature-prior Bass curves scaled so that each passes through the
    one sourced four-wheeler stock figure. Returns, per literature value
    of p, the implied market potential m and the projected stock in the
    given years. Not a fit: one data point fixes one number (m)."""
    stock, year = four_wheeler_stock(), NEPAL_EV_FOUR_WHEELER_STOCK["year"]
    out = {}
    for p in LITERATURE_P_VALUES:
        share = float(cumulative_adoption(year - t0, p, q_lit, 1.0))
        m = stock / share
        out[str(p)] = dict(implied_market_potential_m=float(m),
                           projected_stock={str(y): float(cumulative_adoption(y - t0, p, q_lit, m)) for y in years})
    return dict(method="literature-prior Bass curve scaled to one sourced stock figure; not a fit",
                stock_figure=dict(NEPAL_EV_FOUR_WHEELER_STOCK, four_wheelers_total=stock),
                start_year_t0=t0, q=q_lit, primary_p=LITERATURE_P_PRIMARY, by_literature_p=out)


def project(params, years, t0=T0):
    """years: list of calendar years. Returns cumulative adopters at each."""
    t = np.array([y - t0 for y in years])
    return cumulative_adoption(t, params["p"], params["q"], params["m"])


def growth_factor(params, base_year, target_year, t0=T0):
    """
    Ratio of projected cumulative adoption at target_year vs base_year --
    this is what rescales the spatial demand layer for a future-horizon
    siting run (see phase4_temporal.py).
    """
    base = cumulative_adoption(base_year - t0, params["p"], params["q"], params["m"])
    target = cumulative_adoption(target_year - t0, params["p"], params["q"], params["m"])
    return target / base if base > 0 else float("nan")
