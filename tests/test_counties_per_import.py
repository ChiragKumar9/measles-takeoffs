import polars as pl
import pytest

from outbreak_size.counties_per_import import (
    count_places_with_cases,
    counties_per_import,
    straight_line_trend,
)


def test_a_place_is_a_county_or_a_region_with_a_case_counted_once_a_year():
    records = pl.DataFrame(
        {
            "state": ["A", "A", "A", "B", "B", "C", "C"],
            "county": ["x", "x", "y", "z", None, "w", "w"],
            "year": [2020, 2020, 2020, 2020, 2020, 2021, 2020],
            "cases": [3, 2, 1, 5, 4, 0, 1],
        }
    )
    # 2020: x (two rows, one place), y, z and w: four places; the row of state
    # B without a county is a state-level record, not a place
    # 2021: the only row has no cases
    assert count_places_with_cases(records) == {2020: 4}


def test_counties_per_import_is_places_over_imports():
    # 4 places for 8 imports, 9 places for 3 imports
    ratio = counties_per_import(
        {2020: 4, 2021: 9}, {2020: 8, 2021: 3}, [2020, 2021]
    )
    assert ratio == {2020: 0.5, 2021: 3.0}
    with pytest.raises(AssertionError):
        counties_per_import({2020: 4}, {2020: 0}, [2020])


def test_the_straight_line_goes_through_the_points_it_is_fitted_to():
    # a line of slope 1 through (2021, 1), (2022, 2), (2023, 3): 5 in 2025
    values = {2021: 1.0, 2022: 2.0, 2023: 3.0}
    assert straight_line_trend(
        values, [2021, 2022, 2023], 2025
    ) == pytest.approx(5.0)
    # not on a line: 1, 2, 6 has the least-squares line 3 + 2.5 * (year - 2022)
    values = {2021: 1.0, 2022: 2.0, 2023: 6.0}
    assert straight_line_trend(
        values, [2021, 2022, 2023], 2024
    ) == pytest.approx(3 + 2.5 * 2)
