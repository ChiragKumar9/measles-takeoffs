"""
A sensitivity analysis of the projections to rising international imports
(analysis/table_import_scaling_sensitivity.py): the imports of 2027-2030 are
multiplied by a ramp that reaches twice the level of the baseline in 2030, and
the national cases of each year and their sum over the years are compared with
those of the unchanged projections.

The cases of a year in a posterior draw are as in the projection figures: the
outbreak size of every county times its probability of being seeded, plus its
expected imports (outbreak_size.scenario_tables.cases_with_importations), added
over the counties. The probabilities and the expected imports come from
outbreak_size.future_seeding.FutureSeeding, whose `imports_multiplier` is the
ramp: the imports N of a year are multiplied, the places seeded are rho * N and
the expected imports follow N (the probability is recomputed from the expected
number of places seeded, never scaled by itself). The cumulative cases of a draw
are the sum of its cases of the years (outbreak_size.future_cases), so the spread
of the sum is that of the draws, not a sum of yearly medians.
"""

import numpy as np

from outbreak_size.future_cases import national_total_draws
from outbreak_size.scenario_tables import cases_with_importations

# the imports of the years are multiplied by these factors: they rise in a
# straight line from the level of 2026 (the baseline's level in every year) to
# twice that level in 2030
IMPORT_RAMP = {2027: 1.25, 2028: 1.5, 2029: 1.75, 2030: 2.0}
YEARS = tuple(IMPORT_RAMP)


def national_cases_by_year(draws_of, seeding, years=YEARS):
    """{year: (n_draws,) national cases}: `draws_of(year)` gives the outbreak
    sizes (n_draws, n_counties) of the year and `seeding(year)` the probability
    that each county is seeded and its expected imports, both (n_draws,
    n_counties)."""
    cases = {}
    for year in years:
        probability, counts = seeding(year)
        cases[year] = national_total_draws(
            cases_with_importations(
                np.asarray(draws_of(year), dtype=np.float64),
                probability,
                counts,
            )
        )
    return cases


def interval_text(draws):
    """'median (2.5th-97.5th percentile)' of the draws, with thousands
    separators: the form of the tables of the supplement."""
    low, median, high = np.percentile(draws, [2.5, 50, 97.5])
    return f"{median:,.0f} ({low:,.0f}–{high:,.0f})"
