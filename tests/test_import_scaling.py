import numpy as np
import pytest

from outbreak_size.import_scaling import (
    IMPORT_RAMP,
    interval_text,
    national_cases_by_year,
)


def test_the_ramp_rises_in_a_straight_line_to_twice_the_level_in_2030():
    assert IMPORT_RAMP == {2027: 1.25, 2028: 1.5, 2029: 1.75, 2030: 2.0}


def test_national_cases_are_size_times_probability_plus_imports_summed_over_counties():
    # 2 draws, 3 counties; hand computation for 2027:
    # draw 0: 10*0.5 + 0.1 + 20*0.25 + 0.2 + 30*0.1 + 0.3 = 13.6
    # draw 1: 20*0.5 + 0.1 + 40*0.25 + 0.2 + 60*0.1 + 0.3 = 26.6
    size = np.array([[10.0, 20.0, 30.0], [20.0, 40.0, 60.0]])
    probability = np.tile([0.5, 0.25, 0.1], (2, 1))
    counts = np.tile([0.1, 0.2, 0.3], (2, 1))
    out = national_cases_by_year(
        lambda year: size, lambda year: (probability, counts), years=(2027,)
    )
    assert out[2027] == pytest.approx([13.6, 26.6])


def test_the_interval_text_has_the_median_and_the_95_percent_interval():
    draws = np.arange(0.0, 1001.0)
    assert interval_text(draws) == "500 (25–975)"
    assert interval_text(np.array([1234.4] * 10)) == "1,234 (1,234–1,234)"
