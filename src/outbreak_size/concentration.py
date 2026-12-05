"""
The case-concentration curves of analysis/figure_validation_and_risk_projections.py:
curves of simulated worlds. Every curve ranks the places by the very cases it
adds up (the observed cases by themselves, each simulated world by its own
cases), so there is no ranking by a model, a comparator or the vaccine coverage:
the curve says how concentrated in a few places the cases are. share_below is
the share of the cases that are not in the highest 100 - g% of the places for
each percentile g of the grid, and top_share turns it into the share in the
highest x% of the places (the x axis of the figure): the highest x% of n places
are the top_share_count(x / 100, n) places with the most cases
(outbreak_size.ranking).
"""

import numpy as np

from outbreak_size.ranking import top_share_count

# the percentiles the curves are evaluated at
GRID = np.linspace(0, 100, 1001)
# the two models of the figure
STATISTICAL = "Statistical model"
MECHANISTIC = "Mechanistic model"


def share_below(cases, grid=GRID):
    """The % of the cases that are not in the highest 100 - g% of the places, for
    each percentile g of `grid` (the mirror image of the % in the highest x%,
    `top_share`). The highest x% of n places are the top_share_count(x / 100, n)
    places with the most cases, so their share is the sum of those counts over
    all the cases: the places are ranked by the very cases they add up, places
    that tie have the same cases, and the order they come in changes no curve
    (none is left out or counted whole). A step function, one step for each
    place."""
    ordered = np.sort(np.asarray(cases, dtype=float))[::-1]
    total = ordered.sum()
    if total <= 0:
        return np.zeros(len(grid))
    cumulative = np.concatenate([[0.0], np.cumsum(ordered)])
    top = top_share_count(
        (100 - np.asarray(grid, dtype=float)) / 100, len(ordered)
    )
    return 100 - 100 * cumulative[top] / total


# --- simulated worlds ---------------------------------------------------------

# the band of the simulated worlds: the central 95% of the curves
BAND = (2.5, 97.5)


def self_ranked_curves(cases, kept=None, grid=GRID):
    """
    The curve of each simulated world ranked by its own cases.

    cases: [n_worlds, n_places]. All the places are ranked among themselves
    (`kept` None), or only the places `kept` ([n_worlds, n_places] or
    [n_places] booleans), re-ranked among themselves: the top x% are then those
    of the places kept, and a place kept with no cases counts as a place (the
    outbreak cases of the introductions: the places seeded, or with a case,
    whether or not the outbreak spread). A world with fewer than two places
    ranked, or with no cases in them, has no curve: its row is NaN, and
    `world_band` leaves it out. Returns [n_worlds, len(grid)] (`share_below`
    of each world).
    """
    cases = np.asarray(cases, dtype=float)
    kept = (
        np.ones(cases.shape, dtype=bool)
        if kept is None
        else np.broadcast_to(np.asarray(kept, dtype=bool), cases.shape)
    )
    curves = np.full((cases.shape[0], len(grid)), np.nan)
    for world, row in enumerate(cases):
        ranked = row[kept[world]]
        if len(ranked) < 2 or ranked.sum() <= 0:
            continue
        curves[world] = share_below(ranked, grid)
    return curves


def observed_curve(cases, kept=None, grid=GRID):
    """The curve of the observed cases ranked by themselves, as
    `self_ranked_curves` ranks a world (`kept`: the places ranked, [n_places]
    booleans)."""
    return self_ranked_curves(
        np.asarray(cases, dtype=float)[None, :], kept, grid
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
    places seeded, those whose outbreak size is zero included: the
    introductions, as the observed places with a case are}}, the curves of the
    imports alone among all the places): each [n_worlds, len(GRID)].
    """
    from outbreak_size.future_seeding import world_cases

    curves = {}
    for model, size in sizes.items():
        outbreak, total = world_cases(size, seeded, imports)
        curves[model] = {
            "all": self_ranked_curves(total),
            "outbreak": self_ranked_curves(outbreak, kept=seeded),
        }
    return curves, self_ranked_curves(imports)
