import numpy as np
import pytest

from outbreak_size.scenario_clamp import (
    cap_to_scenario,
    treated_counties,
)

NC_ANCHOR = np.array(
    [[10.0, 5.0, 8.0], [2.0, 1.0, 9.0]]
)  # the scenario of the intervention below


# an intervention in 3 counties and 2 draws against its scenario (NC_ANCHOR as the scenario):
#   county 0 (treated): min(12, 10) = 10 and min(1, 2) = 1    county 1 (treated): min(3, 5) = 3 and min(6, 1) = 1
#   county 2 (not treated): the scenario's own draws 8 and 9, though the run has 99 and 99
INTERVENTION = np.array([[12.0, 3.0, 99.0], [1.0, 6.0, 99.0]])
TREATED = np.array([True, True, False])


def test_an_intervention_has_at_most_the_cases_of_its_scenario_where_it_changes_the_covariates():
    out = cap_to_scenario(INTERVENTION, NC_ANCHOR, TREATED)
    assert out.tolist() == [[10.0, 3.0, 8.0], [1.0, 1.0, 9.0]]
    assert out.dtype == np.float32
    averted = NC_ANCHOR - out
    assert (averted[:, TREATED] >= 0).all() and (
        averted[:, ~TREATED] == 0
    ).all()
    # nothing treated (the placebo, or an intervention that leaves every county as it is): the scenario's draws
    assert np.array_equal(
        cap_to_scenario(INTERVENTION, NC_ANCHOR, np.zeros(3, bool)), NC_ANCHOR
    )
    with pytest.raises(ValueError, match="shape"):
        cap_to_scenario(INTERVENTION[:1], NC_ANCHOR, TREATED)
    with pytest.raises(ValueError, match="one value per county"):
        cap_to_scenario(INTERVENTION, NC_ANCHOR, TREATED[:2])


def test_the_treated_counties_are_those_whose_covariates_change_and_only_in_the_protective_direction():
    scenario = {
        "estimated_mmr_cov": np.array([90.0, 90.0, 100.0]),
        "nonmed_exempt_pct": np.array([5.0, 5.0, 2.0]),
        "med_exempt_pct": np.array([1.0, 1.0, 1.0]),
    }
    # county 0: coverage up; county 1: exemptions down only; county 2 (coverage at the ceiling): unchanged
    run = {
        **scenario,
        "estimated_mmr_cov": np.array([95.0, 90.0, 100.0]),
        "nonmed_exempt_pct": np.array([5.0, 3.0, 2.0]),
    }
    assert treated_counties(run, scenario).tolist() == [True, True, False]
    assert not treated_counties(scenario, scenario).any()
    worse = {**scenario, "med_exempt_pct": np.array([1.0, 2.0, 1.0])}
    with pytest.raises(ValueError, match="med_exempt_pct is less protective"):
        treated_counties(worse, scenario)
