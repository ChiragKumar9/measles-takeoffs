"""The cases projected for the future years, in total over the counties and
(for several years) over the years, draw by draw."""

import numpy as np


def national_total_draws(case_draws):
    """The cases of the whole country in each draw: the sum over the counties
    of the cases of each county, [n_draws, n_counties] -> [n_draws]."""
    return np.asarray(case_draws).sum(axis=1)


def cumulative_total_draws(total_draws_by_year):
    """
    The cases over all the years in each draw: the sum over the years of the
    national total of that draw. The draw i of every year is the same
    posterior sample and the same sample of the imports, so the sum of the
    draw i over the years is one draw of the cumulative total (the
    percentiles of the cumulative total are taken from these sums, never by
    adding the percentiles of the years).

    total_draws_by_year: one [n_draws] array per year, all of the same length.
    """
    lengths = {len(draws) for draws in total_draws_by_year}
    assert len(lengths) == 1, (
        f"the years have different numbers of draws: {lengths}"
    )
    return np.sum(np.stack(total_draws_by_year), axis=0)
