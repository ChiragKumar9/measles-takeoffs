import numpy as np
import pytest

from outbreak_size.future_cases import (
    cumulative_total_draws,
    national_total_draws,
)


def test_the_national_total_is_the_sum_over_the_counties_in_each_draw():
    # 2 draws, 3 counties: draw 0 has 1+2+3 cases, draw 1 has 4+5+6
    draws = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert national_total_draws(draws).tolist() == [6.0, 15.0]


def test_the_cumulative_total_is_the_sum_over_the_years_of_each_draw():
    # draw 0: 3 + 10 = 13; draw 1: 7 + 20 = 27
    year_a = np.array([3.0, 7.0])
    year_b = np.array([10.0, 20.0])
    assert cumulative_total_draws([year_a, year_b]).tolist() == [13.0, 27.0]


def test_the_cumulative_percentiles_come_from_the_sums_not_the_years():
    # the years move in opposite directions in the two draws: every draw of
    # the cumulative total is 10, so it has no spread, while the two years
    # each have the full spread of 0 to 10
    year_a = np.array([0.0, 10.0])
    year_b = np.array([10.0, 0.0])
    total = cumulative_total_draws([year_a, year_b])
    assert total.tolist() == [10.0, 10.0]
    assert np.percentile(total, 97.5) - np.percentile(total, 2.5) == 0.0
    assert np.percentile(year_a, 97.5) - np.percentile(year_a, 2.5) > 9.0


def test_years_with_different_numbers_of_draws_are_refused():
    with pytest.raises(AssertionError):
        cumulative_total_draws([np.zeros(3), np.zeros(4)])
