"""The case-concentration curves (outbreak_size.concentration)."""

import numpy as np
import pytest

from outbreak_size.concentration import (
    BAND,
    GRID,
    average_over_years,
    cumulative_share,
    observed_curve,
    self_ranked_curves,
    top_share,
    world_band,
)


def test_the_share_of_the_cases_at_or_below_a_percentile():
    percentiles = [0.0, 50.0, 100.0]
    cases = [0, 0, 10]
    grid = np.array([-1.0, 0.0, 49.0, 50.0, 99.9, 100.0])
    assert cumulative_share(percentiles, cases, grid).tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        100.0,
    ]
    cases = [2, 3, 5]
    assert cumulative_share(percentiles, cases, grid).tolist() == [
        0.0,
        20.0,
        20.0,
        50.0,
        50.0,
        100.0,
    ]


def test_places_with_the_same_percentile_are_all_in_or_all_out():
    # the places 0 and 1 are tied: the order they come in changes nothing
    percentiles = np.array([10.0, 10.0, 90.0])
    grid = np.array([9.0, 10.0, 89.0, 90.0])
    one = cumulative_share(percentiles, [5, 1, 4], grid)
    other = cumulative_share(percentiles[::-1], [4, 1, 5], grid)
    assert one.tolist() == [0.0, 60.0, 60.0, 100.0]
    assert other.tolist() == one.tolist()


def test_no_cases_gives_a_curve_of_zeros():
    assert cumulative_share([1.0, 2.0], [0, 0]).tolist() == [0.0] * len(GRID)


# --- simulated worlds ----------------------------------------------------------


def test_a_world_ranked_by_its_own_cases_hand_case():
    # one world of 4 places with 0, 0, 10, 30 cases: ranked by their own cases
    # (ordinal) the percentiles are 0, 33.3, 66.7, 100 and the curve is the
    # cumulative share of the 40 cases: 0 up to 66.7 (the place with 10 is at
    # 66.7: 25%), 100 at 100
    grid = np.array([0.0, 33.0, 66.7, 100.0])
    curve = self_ranked_curves([[0, 0, 10, 30]], grid=grid)[0]
    assert curve == pytest.approx([0.0, 0.0, 25.0, 100.0])
    # the observed cases are ranked the same way
    assert observed_curve([0, 0, 10, 30], grid=grid) == pytest.approx(curve)


def test_among_the_places_with_cases_the_ranking_leaves_out_the_others():
    # places with 0, 0, 10, 30 cases: only the last two are ranked, at the
    # percentiles 0 and 100, so the curve is 25% from 0 and 100% at 100
    grid = np.array([0.0, 50.0, 100.0])
    curve = self_ranked_curves([[0, 0, 10, 30]], among_cases=True, grid=grid)[
        0
    ]
    assert curve == pytest.approx([25.0, 25.0, 100.0])
    # tied places share the average percentile: two places of 5 cases are both
    # at 25 among themselves (the average rank of the lowest two) with a third
    # at 100 (10 cases): at 50 the two hold (5 + 5) / 20 = 50% of the cases
    tied = self_ranked_curves([[5, 5, 10]], among_cases=True, grid=grid)[0]
    assert tied == pytest.approx([0.0, 50.0, 100.0])


def test_a_world_with_fewer_than_two_places_with_cases_has_no_curve_among_them():
    curves = self_ranked_curves([[0, 0, 7], [3, 4, 0]], among_cases=True)
    assert np.isnan(curves[0]).all()  # one place with cases: no ranking
    assert not np.isnan(curves[1]).any()
    # the band leaves the world without a curve out
    median, low, high = world_band(curves)
    assert median == pytest.approx(curves[1])
    assert low == pytest.approx(curves[1]) and high == pytest.approx(curves[1])


def test_the_band_is_that_of_the_average_of_the_years_not_the_average_of_the_bands():
    # two worlds, two years: the worlds' curves 0 and 100 in year one, 100 and 0
    # in year two. Averaging the years first gives 50 for both worlds: a band of
    # width zero; the average of the yearly bands would be 0-100 wide.
    year_one = np.array([[0.0, 0.0], [100.0, 100.0]])
    year_two = year_one[::-1]
    average = average_over_years([year_one, year_two])
    assert average == pytest.approx(np.full((2, 2), 50.0))
    median, low, high = world_band(average)
    assert median == pytest.approx([50.0, 50.0])
    assert high - low == pytest.approx([0.0, 0.0])
    wide = world_band(year_one)
    assert wide[2][0] - wide[1][0] > 90
    assert BAND == (2.5, 97.5)


def test_the_band_percentiles_of_a_hundred_worlds():
    curves = np.arange(101, dtype=float)[:, None] * np.ones((1, 3))
    median, low, high = world_band(curves)
    assert median == pytest.approx([50.0] * 3)
    assert low == pytest.approx([2.5] * 3) and high == pytest.approx(
        [97.5] * 3
    )


def test_the_top_share_is_the_share_of_the_cases_in_the_highest_x_percent():
    # 4 places, 0, 0, 10, 30 cases: the top 25% (the place with 30) holds 75% of
    # the cases, the top 50% 100%, the top 0% none
    grid = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    cumulative = np.array([0.0, 0.0, 0.0, 25.0, 100.0])  # cases at or below
    assert top_share(cumulative, grid) == pytest.approx(
        [0.0, 75.0, 100.0, 100.0, 100.0]
    )
    # on the default grid it is its own mirror image
    curve = self_ranked_curves([[0, 0, 10, 30]])[0]
    mirrored = top_share(top_share(curve))
    assert mirrored == pytest.approx(curve)
    with pytest.raises(AssertionError):
        top_share(cumulative, np.array([0.0, 10.0, 30.0, 60.0, 100.0]))
