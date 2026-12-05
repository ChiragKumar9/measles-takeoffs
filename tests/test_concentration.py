"""The case-concentration curves (outbreak_size.concentration)."""

import numpy as np
import pytest

from outbreak_size.concentration import (
    BAND,
    GRID,
    average_over_years,
    observed_curve,
    self_ranked_curves,
    share_below,
    top_share,
    world_band,
)


def test_the_share_of_the_cases_below_a_percentile_is_the_mirror_of_the_top_share():
    # 3 places with 2, 3 and 5 cases: the top x% of 3 places are the ceil(3x/100)
    # places with the most cases: 0% none, 20% and 40% one (5 of 10), 60% and 80% two
    # (8 of 10), 100% all; the share below the percentile g is that of the top 100 - g
    grid = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    curve = share_below([2, 3, 5], grid)
    assert curve.tolist() == [0.0, 0.0, 20.0, 20.0, 50.0, 100.0]
    assert top_share(curve, grid).tolist() == [
        0.0,
        50.0,
        80.0,
        80.0,
        100.0,
        100.0,
    ]
    # one place holds all the cases: it is the top of every x above 0
    assert share_below([0, 0, 9], grid).tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        100.0,
    ]


def test_places_with_the_same_cases_come_in_any_order_and_are_neither_all_in_nor_all_out():
    # cases 10, 10, 5: the top 1 place (33%) holds one of the two tied places
    # (10 of 25 = 40%), the top 2 (67%) both (80%): the tie is split, not left out
    grid = np.array([0.0, 40.0, 70.0, 100.0])
    one = share_below([10, 10, 5], grid)
    other = share_below([5, 10, 10], grid)
    assert one.tolist() == [0.0, 20.0, 60.0, 100.0]
    assert other.tolist() == one.tolist()


def test_a_step_for_each_place_whatever_the_ties():
    # 4 places of 5, 5, 1, 1 cases: the highest x% of 4 places are the ceil(4x/100)
    # largest counts: 25% -> 5/12, 50% -> 10/12, 75% -> 11/12, 100% -> all
    grid = GRID
    top = top_share(share_below([5, 5, 1, 1], grid), grid)
    assert top[250] == pytest.approx(100 * 5 / 12)
    assert top[500] == pytest.approx(100 * 10 / 12)
    assert top[750] == pytest.approx(100 * 11 / 12)
    assert top[1000] == pytest.approx(100.0)
    # the curve is flat between the steps: 25.1% to 50% hold the top 2 places
    assert top[251] == pytest.approx(100 * 10 / 12)
    assert top[251] == top[500]


def test_no_cases_gives_a_curve_of_zeros():
    assert share_below([0, 0]).tolist() == [0.0] * len(GRID)


# --- simulated worlds ----------------------------------------------------------


def test_a_world_ranked_by_its_own_cases_hand_case():
    # one world of 4 places with 0, 0, 10, 30 cases: the top 25% of the places is
    # the place with 30 (75% of the 40 cases), the top 50% adds the 10 (100%): the
    # share below the percentile g is that of the top 100 - g
    grid = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    curve = self_ranked_curves([[0, 0, 10, 30]], grid=grid)[0]
    assert curve == pytest.approx([0.0, 0.0, 0.0, 25.0, 100.0])
    # the observed cases are ranked the same way
    assert observed_curve([0, 0, 10, 30], grid=grid) == pytest.approx(curve)


def test_among_the_places_kept_the_ranking_leaves_out_the_others():
    # places with 0, 0, 10, 30 cases, the last two kept: the top 50% of them is the
    # place with 30 (75% of the cases), so the share below the 50th percentile is 25%
    grid = np.array([0.0, 50.0, 100.0])
    curve = self_ranked_curves(
        [[0, 0, 10, 30]], kept=[[False, False, True, True]], grid=grid
    )[0]
    assert curve == pytest.approx([0.0, 25.0, 100.0])
    # kept places are the same for every world given as one row of places
    curves = self_ranked_curves(
        [[0, 0, 10, 30], [5, 0, 10, 30]],
        kept=[False, False, True, True],
        grid=grid,
    )
    assert curves[0] == pytest.approx(curve) and curves[1] == pytest.approx(
        curve
    )
    # tied places come in any order, with the same cases: cases 10, 10, 5 among
    # themselves, the top 1 of 3 places (the top 30%) holds 10 of 25 (40%), the
    # top 2 (the top 60%) 20 of 25 (80%): the tied places are split, not left out
    grid = np.array([0.0, 40.0, 70.0, 100.0])
    tied = self_ranked_curves([[10, 10, 5]], grid=grid)[0]
    assert tied == pytest.approx([0.0, 20.0, 60.0, 100.0])
    swapped = self_ranked_curves([[5, 10, 10]], grid=grid)[0]
    assert swapped == pytest.approx(tied)


def test_a_kept_place_without_cases_counts_as_a_place_of_the_ranking():
    # the introductions: places with 0, 10, 30 cases, all three kept. The top 40%
    # of 3 places is 2 places holding all the cases, so the share below the 60th
    # percentile is 0; with the place with 0 left out (2 places) the top 40% is
    # 1 place with 75% of the cases, and the share below the 60th would be 25.
    grid = np.array([0.0, 60.0, 100.0])
    kept = self_ranked_curves(
        [[0, 10, 30]], kept=[[True, True, True]], grid=grid
    )[0]
    left_out = self_ranked_curves(
        [[0, 10, 30]], kept=[[False, True, True]], grid=grid
    )[0]
    assert kept == pytest.approx([0.0, 0.0, 100.0])
    assert left_out == pytest.approx([0.0, 25.0, 100.0])


def test_a_world_with_fewer_than_two_places_ranked_or_no_cases_has_no_curve():
    cases = np.array([[0, 0, 7], [3, 4, 0], [0, 0, 5]], dtype=float)
    # kept: the places with cases of each world (world 0 has one: no ranking)
    curves = self_ranked_curves(cases, kept=cases > 0)
    assert np.isnan(curves[0]).all()  # one place kept: no ranking
    assert not np.isnan(curves[1]).any()
    # two places kept, none with cases (world 2: the first two): a curve of 100%
    # in the top of every x would be no curve, so it is NaN too
    zero_total = self_ranked_curves(cases, kept=[[True, True, False]] * 3)
    assert np.isnan(zero_total[0]).all() and np.isnan(zero_total[2]).all()
    assert not np.isnan(
        zero_total[1]
    ).any()  # 3 and 4 cases in the places kept
    assert not np.isnan(
        self_ranked_curves(cases)[0]
    ).any()  # all places: a curve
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
