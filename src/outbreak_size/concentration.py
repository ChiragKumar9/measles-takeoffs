"""
The case-concentration curves of analysis/figure_validation_and_risk_projections.py:
curves of simulated worlds. Every curve ranks the places by the very cases it
adds up (the observed cases by themselves, each simulated world by its own
cases), so there is no ranking by a model, a comparator or the vaccine coverage:
the curve says how concentrated in a few places the cases are. cumulative_share
is the share of the cases in the places at or below each percentile, and
top_share turns it into the share in the highest x% of the places (the x axis
of the figure). The percentile is that of outbreak_size.ranking (0 for the
lowest place, 100 for the highest).
"""

import numpy as np

from outbreak_size.ranking import percentile_of_scores

# the percentiles the curves are evaluated at
GRID = np.linspace(0, 100, 1001)
# the two models of the figure
STATISTICAL = "Statistical model"
MECHANISTIC = "Mechanistic model"


def cumulative_share(percentiles, cases, grid=GRID):
    """The % of the cases that are in the places with a percentile at or below
    each value of `grid` (places with the same percentile are all in or all
    out, so the order of tied places does not matter)."""
    order = np.argsort(np.asarray(percentiles, dtype=float), kind="stable")
    sorted_percentiles = np.asarray(percentiles, dtype=float)[order]
    cumulative = np.concatenate(
        [[0.0], np.cumsum(np.asarray(cases, dtype=float)[order])]
    )
    total = cumulative[-1]
    if total <= 0:
        return np.zeros(len(grid))
    at_or_below = np.searchsorted(sorted_percentiles, grid, side="right")
    return 100 * cumulative[at_or_below] / total


# --- simulated worlds ---------------------------------------------------------

# the band of the simulated worlds: the central 95% of the curves
BAND = (2.5, 97.5)


def self_ranked_curves(cases, among_cases=False, grid=GRID):
    """
    The curve of each simulated world ranked by its own cases.

    cases: [n_worlds, n_places]. All the places are ranked among themselves
    (`among_cases` False: places with the same cases in any order, which
    changes no curve), or only the places with cases of the world, re-ranked among
    themselves (`among_cases` True: tied places share the average rank). A
    world with fewer than two places with cases has no such curve: its row is
    NaN, and `world_band` leaves it out. Returns [n_worlds, len(grid)].
    """
    cases = np.asarray(cases, dtype=float)
    curves = np.full((cases.shape[0], len(grid)), np.nan)
    for world, row in enumerate(cases):
        if among_cases:
            kept = row > 0
            if kept.sum() < 2:
                continue
            curves[world] = cumulative_share(
                percentile_of_scores(row[kept]), row[kept], grid
            )
        else:
            curves[world] = cumulative_share(
                percentile_of_scores(row, "ordinal"), row, grid
            )
    return curves


def observed_curve(cases, among_cases=False, grid=GRID):
    """The curve of the observed cases ranked by themselves, as
    `self_ranked_curves` ranks a world."""
    return self_ranked_curves(
        np.asarray(cases, dtype=float)[None, :], among_cases, grid
    )[0]


def world_band(curves):
    """(median, lower, upper) over the worlds of the curves [n_worlds, G]; the
    lower and upper are the BAND percentiles. Worlds without a curve (NaN) are
    left out."""
    low, high = BAND
    return (
        np.nanmedian(curves, axis=0),
        np.nanpercentile(curves, low, axis=0),
        np.nanpercentile(curves, high, axis=0),
    )


def average_over_years(curves_by_year):
    """The equal-weight mean over the years of the curves of the same worlds:
    curves_by_year [n_years, n_worlds, G] -> [n_worlds, G]. The mean of a
    world's yearly curves comes BEFORE the band, so the band is that of the
    average, not the average of the bands."""
    return np.mean(np.asarray(curves_by_year, dtype=float), axis=0)


def top_share(curve, grid=GRID):
    """The % of the cases in the places in the highest x% (x on `grid`), from a
    curve of the % of the cases at or below each percentile of `grid`. The grid
    must run from 0 to 100 in equal steps, so that the percentile 100 - x is on
    it."""
    assert np.allclose(grid, 100 - np.asarray(grid)[::-1])
    return 100 - np.asarray(curve, dtype=float)[::-1]


def year_world_curves(sizes, seeded, imports):
    """
    The curves of the simulated worlds of one year, each ranked by its own
    cases. sizes: {model: [n_worlds, n_places] outbreak sizes}; seeded and
    imports: the seeding of the worlds (future_seeding.draw_seeding, the same
    for every model of the year). Returns ({model: {"all": the cases with
    imports among all the places, "outbreak": the outbreak cases among the
    places with outbreak cases}}, the curves of the imports alone among all the
    places): each [n_worlds, len(GRID)].
    """
    from outbreak_size.future_seeding import world_cases

    curves = {}
    for model, size in sizes.items():
        outbreak, total = world_cases(size, seeded, imports)
        curves[model] = {
            "all": self_ranked_curves(total),
            "outbreak": self_ranked_curves(outbreak, among_cases=True),
        }
    return curves, self_ranked_curves(imports)
