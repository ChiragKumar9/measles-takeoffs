"""Tables of the future projections (outbreak_size.scenario_tables)."""

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from outbreak_size import scenario_tables as st

# --- pieces --------------------------------------------------------------------


def test_cases_are_prediction_times_probability_plus_importations():
    out = st.cases_with_importations(
        jnp.array([[10.0, 20.0]]),
        jnp.array([[0.5, 0.25]]),
        jnp.array([[1.0, 3.0]]),
    )
    assert out.tolist() == [[6.0, 8.0]]  # 10 * 0.5 + 1 and 20 * 0.25 + 3


def test_percent_change_is_zero_where_the_baseline_has_no_cases():
    out = st.percent_change(
        jnp.array([[15.0, 5.0, 3.0]]), jnp.array([[10.0, 10.0, 0.0]])
    )
    assert out.tolist() == [[50.0, -50.0, 0.0]]  # type: ignore


def test_draw_summary_has_mean_median_and_the_95_percent_interval():
    mean, median, lower, upper = st.draw_summary(
        jnp.array([1.0, 2.0, 3.0, 9.0])
    )
    assert float(mean) == pytest.approx(3.75)
    assert float(median) == pytest.approx(2.5)
    assert float(lower) == pytest.approx(1.075, rel=1e-5)
    assert float(upper) == pytest.approx(8.55, rel=1e-5)


def test_draw_summary_along_an_axis_summarizes_each_unit():
    draws = jnp.array([[1.0, 10.0], [3.0, 20.0]])
    mean, median, _, _ = st.draw_summary(draws, axis=0)
    assert mean.tolist() == [2.0, 15.0] and median.tolist() == [2.0, 15.0]


def test_quantiles_by_column_interpolate_between_the_order_statistics():
    # five draws of two units; the order statistics of the first unit are 0..4,
    # of the second 10, 20, 30, 40, 50. With n = 5 the 2.5th percentile is at
    # position 0.025 * 4 = 0.1 (0.9 of the lowest + 0.1 of the next), the 97.5th
    # at 3.9 (0.1 of the 4th + 0.9 of the largest) and the median at 2
    draws = np.array(
        [[4.0, 10.0], [0.0, 30.0], [2.0, 20.0], [1.0, 40.0], [3.0, 50.0]]
    )
    median, lower, upper = st._quantiles_by_column(draws, [50.0, 2.5, 97.5])
    assert median.tolist() == [2.0, 30.0]
    assert lower.tolist() == pytest.approx([0.1, 11.0])
    assert upper.tolist() == pytest.approx([3.9, 49.0])


def test_quantiles_by_column_equal_numpy_on_draws_with_ties_and_zeros():
    rng = np.random.default_rng(1)
    draws = np.exp(rng.normal(0, 2, (2000, 40))) * rng.choice(
        [0.0, 1.0], size=(2000, 40), p=[0.3, 0.7]
    )
    got = st._quantiles_by_column(draws, [50.0, 2.5, 97.5])
    expected = np.percentile(draws, [50.0, 2.5, 97.5], axis=0)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_draw_summary_by_column_agrees_with_jax_in_double_precision():
    from jax.experimental import enable_x64

    rng = np.random.default_rng(2)
    draws = np.exp(rng.normal(0, 1.5, (800, 30)))
    with enable_x64():
        samples = jnp.asarray(draws)
        mean, median, lower, upper = st.draw_summary(samples, axis=0)
        reference = (
            jnp.median(samples, axis=0),
            jnp.percentile(samples, 2.5, axis=0),
            jnp.percentile(samples, 97.5, axis=0),
        )
    assert np.asarray(median) == pytest.approx(
        np.asarray(reference[0]), rel=1e-13
    )
    assert np.asarray(lower) == pytest.approx(
        np.asarray(reference[1]), rel=1e-13
    )
    assert np.asarray(upper) == pytest.approx(
        np.asarray(reference[2]), rel=1e-13
    )
    assert np.asarray(mean) == pytest.approx(draws.mean(axis=0), rel=1e-12)


def test_draw_summary_by_column_keeps_a_nan_in_its_column_only():
    from jax.experimental import enable_x64

    draws = np.array([[1.0, np.nan], [2.0, 5.0], [3.0, 6.0]])
    with enable_x64():
        _, median, lower, upper = st.draw_summary(jnp.asarray(draws), axis=0)
    assert median.tolist()[0] == 2.0 and np.isnan(median.tolist()[1])
    assert np.isnan(lower.tolist()[1]) and np.isnan(upper.tolist()[1])


def test_risk_ranks_by_cases_and_by_incidence():
    """Unit 0 has the most cases but the largest population, so it is the
    highest by count and the lowest by incidence."""
    cases = jnp.array([[10.0, 5.0, 2.0]] * 3)
    count_rank, incidence_rank = st.risk_ranks(
        cases, jnp.array([1000.0, 10.0, 1.0])
    )
    assert count_rank.tolist() == pytest.approx([100.0, 50.0, 0.0])
    assert incidence_rank.tolist() == pytest.approx([0.0, 50.0, 100.0])


@pytest.mark.parametrize(
    "scenario",
    [
        "targeted_worsening",
        "universal_worsening",
        "targeted_improvement",
        "universal_improvement",
        "no_change",
        "baseline",
    ],
)
def test_a_scenarios_draws_are_not_bounded_by_the_baseline(scenario):
    # a worsening scenario below the baseline (or an improving one above it)
    # in a county stays as the model drew it
    samples = {
        ("baseline", 2027): jnp.array([[5.0, 4.0, 5.0]]),
        (scenario, 2027): jnp.array([[3.0, 7.0, 9.0]]),
    }
    raw = st._scenario_samples(scenario, 2027, samples, 3)
    assert raw.tolist() == [[3.0, 7.0, 9.0]]


# --- the vaccination scenario tables -------------------------------------------

LABELS = {
    "baseline": "Baseline",
    "targeted_worsening": "Worse",
    "no_change": "None",
}
FIPS = ["01", "02", "03"]


def base_df():
    return pl.DataFrame(
        {
            "fips": FIPS,
            "state": ["A", "A", "B"],
            "county": ["x", "y", "z"],
            "pop": [100, 400, 1000],
        }
    )


def samples_by_scenario(years=(2026, 2027)):
    """Constant draws (3) of the outbreak cases of the three counties."""
    out = {}
    for scenario, cases in (
        ("baseline", [10.0, 20.0, 30.0]),
        ("targeted_worsening", [5.0, 40.0, 30.0]),
        ("no_change", [10.0, 20.0, 30.0]),
    ):
        for year in years:
            out[(scenario, year)] = jnp.array([cases] * 3)
    return out


def scenario_table(**overrides):
    args = dict(
        vaccination_scenarios=["baseline", "targeted_worsening"],
        future_years=[2026, 2027],
        future_base_df=base_df(),
        all_future_samples=samples_by_scenario(),
        importation_samples=jnp.full((3, 3), 0.5),
        importation_count_samples=jnp.full((3, 3), 1.0),
        import_probability_samples=jnp.full((3, 3), 0.5),
        scenario_labels=LABELS,
    )
    args.update(overrides)
    return st.vaccination_scenario_effects(**args)


def test_scenario_table_has_a_row_per_county_year_and_scenario():
    out = scenario_table()
    assert out.height == 3 * 2 * 2
    assert out.select("vaccination_scenario").unique().height == 2
    assert out.columns[:5] == [
        "state",
        "county",
        "fips",
        "year",
        "vaccination_scenario",
    ]
    assert set(out["vaccination_scenario"]) == {"Baseline", "Worse"}
    # sorted by scenario, year, state and county
    assert out.head(3)["county"].to_list() == ["x", "y", "z"]


def test_scenario_table_ranks_counties_by_cases_and_by_incidence():
    """Baseline cases are 0.5 * [10, 20, 30] + 1 = [6, 11, 16] (the incidence
    [0.06, 0.0275, 0.016]): the counties rise by cases and fall by incidence."""
    out = scenario_table(
        vaccination_scenarios=["baseline"], future_years=[2026]
    )
    assert out["count_risk_percentile"].to_list() == pytest.approx(
        [0.0, 50.0, 100.0]
    )
    assert out["incidence_risk_percentile"].to_list() == pytest.approx(
        [100.0, 50.0, 0.0]
    )


def test_scenario_table_importation_columns_summarize_the_draws():
    probabilities = jnp.array(
        [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [0.2, 0.2, 0.2]]
    )
    out = scenario_table(
        vaccination_scenarios=["baseline"],
        future_years=[2026],
        import_probability_samples=probabilities,
    )
    assert out["importation_probability_mean"].to_list() == pytest.approx(
        [0.2, 0.2, 0.2]
    )
    assert out["importation_probability_median"].to_list() == pytest.approx(
        [0.2] * 3
    )
    assert out["importation_probability_p025"].to_list()[0] == pytest.approx(
        0.105, rel=1e-5
    )
    assert out["importation_probability_p975"].to_list()[0] == pytest.approx(
        0.295, rel=1e-5
    )


def test_scenario_table_has_the_expected_cases_with_importations():
    """Baseline cases are 0.5 * [10, 20, 30] + 1 = [6, 11, 16] in every
    draw, so the mean, the median and the ends of the interval are those."""
    out = scenario_table(
        vaccination_scenarios=["baseline"], future_years=[2026]
    )
    for statistic in ("mean", "median", "p025", "p975"):
        assert out[f"expected_cases_{statistic}"].to_list() == pytest.approx(
            [6.0, 11.0, 16.0]
        )
    # draws that differ: the county's cases are 0.5 * draw + 1, with the
    # outbreak draws 10, 20 and 30
    varying = jnp.array([[10.0] * 3, [20.0] * 3, [30.0] * 3])
    out = scenario_table(
        vaccination_scenarios=["baseline"],
        future_years=[2026],
        all_future_samples={("baseline", 2026): varying},
    )
    assert out["expected_cases_mean"].to_list() == pytest.approx([11.0] * 3)
    assert out["expected_cases_median"].to_list() == pytest.approx([11.0] * 3)
    # the 2.5% and 97.5% percentiles of 6, 11 and 16
    assert out["expected_cases_p025"].to_list() == pytest.approx([6.25] * 3)
    assert out["expected_cases_p975"].to_list() == pytest.approx([15.75] * 3)


def test_a_worsening_scenario_is_bounded_by_the_first_years_baseline():
    """Cases of county x under the worsening scenario (5) are below the
    baseline's of 2026 (10), so they are raised to 10 before the table is
    made: its cases (and rank) are those after the bound, in 2027 as well,
    whatever the baseline of 2027 is (here 100 everywhere)."""
    samples = samples_by_scenario()
    for year in (2027,):
        samples[("baseline", year)] = jnp.full((3, 3), 100.0)
    out = scenario_table(
        vaccination_scenarios=["targeted_worsening"],
        future_years=[2026, 2027],
        all_future_samples=samples,
    )
    # county x: 5 is raised to 10, y stays 40 (above 20), z stays 30
    cases = 0.5 * np.array([10.0, 40.0, 30.0]) + 1  # [6, 21, 16]
    expected_rank = (np.argsort(np.argsort(cases)) / 2 * 100).tolist()
    for year in (2026, 2027):
        ranks = out.filter(pl.col("year") == year)["count_risk_percentile"]
        assert ranks.to_list() == pytest.approx(expected_rank)


def test_scenario_table_refuses_draws_with_another_number_of_counties():
    samples = samples_by_scenario()
    samples[("baseline", 2026)] = jnp.zeros((3, 2))
    with pytest.raises(ValueError, match="expected 3 counties, got 2"):
        scenario_table(all_future_samples=samples)


def state_scenario_table(**overrides):
    args = dict(
        vaccination_scenarios=["baseline"],
        future_years=[2026],
        future_base_df=base_df(),
        all_future_samples=samples_by_scenario(),
        importation_samples=jnp.full((3, 3), 0.5),
        importation_count_samples=jnp.full((3, 3), 1.0),
        import_probability_samples=jnp.full((3, 3), 0.5),
        scenario_labels=LABELS,
    )
    args.update(overrides)
    return st.state_vaccination_scenario_effects(**args)


def test_state_scenario_table_sums_counties_and_ranks_the_states():
    """State A is counties x and y (cases 6 + 11 = 17, population 500),
    state B is county z (16, population 1000): A is higher by cases (100 against
    0) and by incidence (0.034 against 0.016)."""
    out = state_scenario_table()
    assert out["state"].to_list() == ["A", "B"]
    assert out["count_risk_percentile"].to_list() == pytest.approx(
        [100.0, 0.0]
    )
    assert out["incidence_risk_percentile"].to_list() == pytest.approx(
        [100.0, 0.0]
    )


def test_state_importation_probability_is_the_chance_of_at_least_one_import():
    """State A has counties with probability 0.5 and 0.5 in every draw:
    1 - 0.5 * 0.5 = 0.75, and they are expected to have 0.5 + 0.5 = 1
    counties with an import."""
    out = state_scenario_table()
    a = out.filter(pl.col("state") == "A").row(0, named=True)
    b = out.filter(pl.col("state") == "B").row(0, named=True)
    assert a["importation_probability_mean"] == pytest.approx(0.75)
    assert a["expected_counties_with_import_mean"] == pytest.approx(1.0)
    assert b["importation_probability_mean"] == pytest.approx(0.5)
    assert b["expected_counties_with_import_median"] == pytest.approx(0.5)


# --- the intervention tables ----------------------------------------------------

INTERVENTION_LABELS = {"ban": "Ban", "improve": "Improve"}


def baseline_draws(scenario, year):
    return jnp.array([[10.0, 20.0, 30.0, 40.0]] * 3)


def intervention_pkg(intervention, scenario, year):
    """The intervention projects counties 01, 02 and 04 only (not 03); under
    'ban' they have 5, 10 and 40 cases, under 'improve' as many as the
    baseline."""
    cases = {"ban": [5.0, 10.0, 40.0], "improve": [10.0, 20.0, 40.0]}[
        intervention
    ]
    return {
        "fips": ["01", "02", "04"],
        "predictions": jnp.array([cases] * 3),
        # counties 01 and 02 are intervened, 04 is not
        "intervention_applied": [True, True, False],
    }


BASELINE_FIPS = ["01", "02", "03", "04"]
LOCATIONS = pl.DataFrame(
    {
        "fips": BASELINE_FIPS,
        "state": ["A", "A", "B", "B"],
        "county": ["x", "y", "z", "w"],
        "pop": [100, 400, 1000, 500],
        "kindergarten_cohort": [10.0, 40.0, 100.0, 50.0],
    }
)


def flat_coverage_change(intervention, scenario, year):
    """+5 points in every county, every year."""
    return {fips: 5.0 for fips in BASELINE_FIPS}


def intervention_args(
    load_intervention=intervention_pkg,
    years=(2026, 2027),
    load_coverage_change=flat_coverage_change,
):
    return dict(
        interventions=["ban", "improve"],
        vaccination_scenarios=["baseline"],
        future_years=list(years),
        load_baseline=baseline_draws,
        load_intervention=load_intervention,
        importation_samples=jnp.full((3, 4), 1.0),
        importation_count_samples=jnp.zeros((3, 4)),
        baseline_fips=BASELINE_FIPS,
        scenario_labels={"baseline": "Baseline"},
        intervention_labels=INTERVENTION_LABELS,
        load_coverage_change=load_coverage_change,
    )


def nationwide_args():
    """The arguments of the nationwide table (it has no doses)."""
    args = intervention_args()
    del args["load_coverage_change"]
    return args


def test_county_effects_cover_the_counties_both_project():
    out = st.county_intervention_effects(
        locations=LOCATIONS, **intervention_args()
    )
    assert sorted(set(out["fips"])) == ["01", "02", "04"]  # not county 03
    assert out.height == 3 * 2 * 2  # counties, years and interventions
    assert out["intervention"].unique().sort().to_list() == ["Ban", "Improve"]


def test_county_effects_carry_the_population_of_each_county():
    """The population of each county (the one its incidence percentile uses)
    is a column of every row, the same in every year, intervention and
    scenario."""
    out = st.county_intervention_effects(
        locations=LOCATIONS, **intervention_args()
    )
    expected = dict(zip(LOCATIONS["fips"], LOCATIONS["pop"]))
    assert out["population"].to_list() == [
        expected[fips] for fips in out["fips"]
    ]
    assert out.columns.index("population") == out.columns.index("fips") + 1


def test_county_doses_are_two_per_added_child_floored_and_cumulative():
    """Cohorts 10 (county 01), 40 (02) and 50 (04). County 01 gains 5 points
    in 2026 (5% of 10 = 0.5 children, 1 dose) and loses 3 in 2027 (floored:
    no doses); county 02 gains 10 points each year (4 children, 8 doses a
    year, 8 then 16 in all); county 04 gains none."""
    changes = {
        2026: {"01": 5.0, "02": 10.0, "03": 0.0, "04": 0.0},
        2027: {"01": -3.0, "02": 10.0, "03": 0.0, "04": 0.0},
    }

    def load_coverage_change(intervention, scenario, year):
        return changes[year]

    out = st.county_intervention_effects(
        locations=LOCATIONS,
        **intervention_args(load_coverage_change=load_coverage_change),
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("fips", "year")
    by_county = {
        fips: ban.filter(pl.col("fips") == fips) for fips in ("01", "02", "04")
    }
    assert by_county["01"]["kindergarten_cohort"].to_list() == [10.0, 10.0]
    assert by_county["01"]["coverage_increase_pp"].to_list() == [5.0, 0.0]
    assert by_county["01"]["additional_doses"].to_list() == pytest.approx(
        [1.0, 0.0]
    )
    assert by_county["01"][
        "cumulative_additional_doses"
    ].to_list() == pytest.approx([1.0, 1.0])
    assert by_county["02"]["additional_doses"].to_list() == pytest.approx(
        [8.0, 8.0]
    )
    assert by_county["02"][
        "cumulative_additional_doses"
    ].to_list() == pytest.approx([8.0, 16.0])
    assert by_county["04"]["cumulative_additional_doses"].to_list() == [0, 0]
    # the cumulative sum restarts for each intervention
    improve = out.filter(
        (pl.col("intervention") == "Improve") & (pl.col("fips") == "02")
    ).sort("year")
    assert improve["cumulative_additional_doses"].to_list() == pytest.approx(
        [8.0, 16.0]
    )


def test_a_county_missing_from_the_coverage_changes_is_an_error():
    def load_coverage_change(intervention, scenario, year):
        return {"01": 5.0, "02": 5.0}  # no county 04

    with pytest.raises(KeyError):
        st.county_intervention_effects(
            locations=LOCATIONS,
            **intervention_args(load_coverage_change=load_coverage_change),
        )


def test_county_percent_change_is_against_the_baseline_and_cumulates():
    """Under 'ban' county 01 has 5 cases against the baseline's 10 in each
    year: -50% each year, and -50% cumulatively (10 against 20). County 04 has
    as many cases as the baseline (0%)."""
    out = st.county_intervention_effects(
        locations=LOCATIONS, **intervention_args()
    )
    ban = out.filter(pl.col("intervention") == "Ban")
    x = ban.filter(pl.col("fips") == "01").sort("year")
    assert x["pct_change_mean"].to_list() == pytest.approx([-50.0, -50.0])
    assert x["cumulative_pct_change_mean"].to_list() == pytest.approx(
        [-50.0, -50.0]
    )
    w = ban.filter(pl.col("fips") == "04")
    assert w["pct_change_mean"].to_list() == pytest.approx([0.0, 0.0])
    improve = out.filter(pl.col("intervention") == "Improve")
    assert improve["pct_change_mean"].to_list() == pytest.approx([0.0] * 6)


def test_cumulative_change_weights_the_years_by_their_cases():
    """Baseline cases of county 01 are 10 in 2026 and 30 in 2027; the
    intervention's are 5 and 30: single-year changes -50% and 0%, but over
    both years 35 against 40 is -12.5%."""

    def load_baseline(scenario, year):
        value = 10.0 if year == 2026 else 30.0
        return jnp.array([[value, 20.0, 30.0, 40.0]] * 3)

    def load_intervention(intervention, scenario, year):
        value = 5.0 if year == 2026 else 30.0
        return {
            "fips": ["01", "02", "04"],
            "predictions": jnp.array([[value, 20.0, 40.0]] * 3),
            "intervention_applied": [True, True, False],
        }

    args = intervention_args(load_intervention)
    args["load_baseline"] = load_baseline
    out = st.county_intervention_effects(locations=LOCATIONS, **args)
    x = out.filter(
        (pl.col("fips") == "01") & (pl.col("intervention") == "Ban")
    )
    x = x.sort("year")
    assert x["pct_change_mean"].to_list() == pytest.approx([-50.0, 0.0])
    assert x["cumulative_pct_change_mean"].to_list() == pytest.approx(
        [-50.0, -12.5]
    )


def test_an_intervention_that_changes_its_counties_between_years_is_refused():
    def load_intervention(intervention, scenario, year):
        pkg = intervention_pkg(intervention, scenario, year)
        if year == 2027:
            pkg["fips"] = ["02", "01", "04"]  # another order
        return pkg

    with pytest.raises(ValueError):
        st.county_intervention_effects(
            locations=LOCATIONS, **intervention_args(load_intervention)
        )


def test_state_doses_sum_the_counties_doses():
    """State A (counties 01 and 02, cohorts 10 and 40): 1 + 8 = 9 doses in
    2026, then 0 (county 01 below the baseline, floored) + 8 = 8 in 2027,
    17 in all; state B (county 04, cohort 50) gets none."""
    changes = {
        2026: {"01": 5.0, "02": 10.0, "03": 0.0, "04": 0.0},
        2027: {"01": -3.0, "02": 10.0, "03": 0.0, "04": 0.0},
    }
    out = st.state_intervention_effects(
        locations=LOCATIONS,
        **intervention_args(
            load_coverage_change=lambda intervention, scenario, year: changes[
                year
            ]
        ),
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("state", "year")
    a = ban.filter(pl.col("state") == "A")
    b = ban.filter(pl.col("state") == "B")
    assert a["kindergarten_cohort"].to_list() == [50.0, 50.0]
    assert a["additional_doses"].to_list() == pytest.approx([9.0, 8.0])
    assert a["cumulative_additional_doses"].to_list() == pytest.approx(
        [9.0, 17.0]
    )
    assert b["kindergarten_cohort"].to_list() == [50.0, 50.0]
    assert b["cumulative_additional_doses"].to_list() == [0.0, 0.0]


def test_state_effects_sum_the_counties_of_each_state():
    """Under 'ban' state A (counties 01 and 02) has 5 + 10 = 15 cases against
    30 (-50%); state B has only county 04 here, with 40 against 40 (the
    unprojected county 03 is not in either)."""
    out = st.state_intervention_effects(
        locations=LOCATIONS, **intervention_args()
    )
    ban = out.filter(
        (pl.col("intervention") == "Ban") & (pl.col("year") == 2026)
    )
    changes = dict(zip(ban["state"], ban["pct_change_mean"]))
    assert changes["A"] == pytest.approx(-50.0)
    assert changes["B"] == pytest.approx(0.0)
    assert out.height == 2 * 2 * 2  # states, years and interventions


def test_nationwide_summary_has_baseline_and_interventions():
    out = st.nationwide_summary(**nationwide_args())
    assert out["intervention"].unique().sort().to_list() == [
        "Ban",
        "Improve",
        "baseline",
    ]
    baseline = out.filter(pl.col("intervention") == "baseline").sort("year")
    # all four counties: 10 + 20 + 30 + 40 (each draw, importation probability 1)
    assert baseline["single_year_cases_mean"].to_list() == pytest.approx(
        [100.0, 100.0]
    )
    assert baseline["cumulative_cases_mean"].to_list() == pytest.approx(
        [100.0, 200.0]
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("year")
    # the counties both project: 5 + 10 + 40 = 55 a year
    assert ban["single_year_cases_mean"].to_list() == pytest.approx(
        [55.0, 55.0]
    )
    assert ban["cumulative_cases_median"].to_list() == pytest.approx(
        [55.0, 110.0]
    )
    assert ban["single_year_cases_p025"].to_list() == pytest.approx(
        [55.0, 55.0]
    )


# --- the clamp to the baseline and the percent averted ----------------------------


def test_percent_averted_is_positive_when_cases_are_averted():
    out = st.percent_averted(
        jnp.array([[15.0, 5.0, 3.0]]), jnp.array([[10.0, 10.0, 0.0]])
    )
    assert out.tolist() == [[-50.0, 50.0, 0.0]]  # type: ignore


def test_clamp_takes_the_smaller_draw_where_intervened_and_leaves_the_rest_alone():
    predictions = jnp.array([[5.0, 30.0, 12.0], [12.0, 10.0, 7.0]])
    baseline = jnp.array([[10.0, 20.0, 9.0], [10.0, 20.0, 9.0]])
    out = st.clamp_to_baseline(
        "ban", predictions, baseline, [True, True, False]
    )
    # draw 1: min(5, 10), min(30, 20), the intervention's own 12 (above the
    # baseline's 9: not clamped); draw 2: min(12, 10), min(10, 20), its own 7
    assert out.tolist() == [[5.0, 20.0, 12.0], [10.0, 10.0, 7.0]]


def test_the_clamp_refuses_remove_bans():
    with pytest.raises(ValueError):
        st.clamp_to_baseline(
            "remove_bans", jnp.ones((2, 1)), jnp.ones((2, 1)), [True]
        )


def raising_pkg(intervention, scenario, year):
    """County 01 (intervened) has 30 cases against the baseline's 10 (the
    model says the intervention raised them); county 02 (intervened) has 10
    against 20; county 04 (not intervened) has 45 against the baseline's 40."""
    return {
        "fips": ["01", "02", "04"],
        "predictions": jnp.array([[30.0, 10.0, 45.0]] * 3),
        "intervention_applied": [True, True, False],
    }


def test_the_county_table_clamps_the_draws_and_flags_the_intervened_counties():
    out = st.county_intervention_effects(
        locations=LOCATIONS, **intervention_args(raising_pkg)
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("fips", "year")
    one = ban.filter(pl.col("fips") == "01")
    assert one["pct_change_mean"].to_list() == pytest.approx([0.0, 0.0])
    two = ban.filter(pl.col("fips") == "02")
    assert two["pct_change_mean"].to_list() == pytest.approx([-50.0, -50.0])
    # the county that is not intervened keeps the intervention's own draws
    # (45 against the baseline's 40): it is not clamped
    four = ban.filter(pl.col("fips") == "04")
    assert four["pct_change_mean"].to_list() == pytest.approx([12.5, 12.5])
    assert one["intervened"].to_list() == [True, True]
    assert four["intervened"].to_list() == [False, False]


def test_without_the_clamp_the_county_table_keeps_the_draws_as_saved():
    out = st.county_intervention_effects(
        locations=LOCATIONS,
        clamp_draws=False,
        **intervention_args(raising_pkg),
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("fips", "year")
    one = ban.filter(pl.col("fips") == "01")
    assert one["pct_change_mean"].to_list() == pytest.approx([200.0, 200.0])
    four = ban.filter(pl.col("fips") == "04")
    assert four["pct_change_mean"].to_list() == pytest.approx([12.5, 12.5])


def test_nationwide_summary_reports_the_percent_averted_in_all_counties_and_in_the_touched_ones():
    out = st.nationwide_summary(**nationwide_args())
    ban = out.filter(pl.col("intervention") == "Ban").sort("year")
    # the counties both project (01, 02, 04): the baseline has 10 + 20 + 40 = 70
    # cases a year, the intervention 5 + 10 + 40 = 55: 15 / 70 averted; in the
    # intervened counties (01, 02): 15 of 30 = 50%
    assert ban["single_year_pct_averted_median"].to_list() == pytest.approx(
        [100 * 15 / 70] * 2
    )
    assert ban["cumulative_pct_averted_median"].to_list() == pytest.approx(
        [100 * 15 / 70] * 2
    )
    assert ban[
        "single_year_pct_averted_touched_median"
    ].to_list() == pytest.approx([50.0, 50.0])
    assert ban[
        "cumulative_pct_averted_touched_p975"
    ].to_list() == pytest.approx([50.0, 50.0])
    baseline = out.filter(pl.col("intervention") == "baseline")
    assert baseline["single_year_pct_averted_median"].null_count() == 2


# --- a seeding that differs by year ---------------------------------------------


def seeding_by_year(year):
    """Every county is seeded with probability 1 in 2026 and 0.5 in 2027, with
    no imports."""
    return jnp.full((3, 4), 1.0 if year == 2026 else 0.5), jnp.zeros((3, 4))


def test_the_tables_take_the_importation_draws_of_each_year_from_a_function():
    args = nationwide_args()
    args["importation_samples"] = seeding_by_year
    args["importation_count_samples"] = None
    out = st.nationwide_summary(**args)
    baseline = out.filter(pl.col("intervention") == "baseline").sort("year")
    # all four counties: 100 cases at probability 1 (2026), 50 at 0.5 (2027)
    assert baseline["single_year_cases_mean"].to_list() == pytest.approx(
        [100.0, 50.0]
    )
    ban = out.filter(pl.col("intervention") == "Ban").sort("year")
    assert ban["single_year_cases_mean"].to_list() == pytest.approx(
        [55.0, 27.5]
    )
    # the percent averted is the same in both years (15 of 70 cases)
    assert ban["single_year_pct_averted_median"].to_list() == pytest.approx(
        [100 * 15 / 70] * 2
    )


def test_the_importation_columns_are_the_import_probability_not_the_seeding_one():
    # the seeding of a year (probability 1.0 in 2026 and 0.5 in 2027) makes the
    # cases; the importation columns are the probability of an import, 0.2 in
    # every year
    out = st.vaccination_scenario_effects(
        vaccination_scenarios=["baseline"],
        future_years=[2026, 2027],
        future_base_df=pl.DataFrame(
            {
                "fips": ["01", "02"],
                "state": ["A", "A"],
                "county": ["x", "y"],
                "pop": [100, 400],
            }
        ),
        all_future_samples={
            ("baseline", 2026): jnp.array([[10.0, 20.0]] * 3),
            ("baseline", 2027): jnp.array([[10.0, 20.0]] * 3),
        },
        importation_samples=lambda year: (
            jnp.full((3, 2), 1.0 if year == 2026 else 0.5),
            jnp.zeros((3, 2)),
        ),
        importation_count_samples=None,
        import_probability_samples=jnp.full((3, 2), 0.2),
        scenario_labels={"baseline": "Baseline"},
    ).sort("fips", "year")
    one = out.filter(pl.col("fips") == "01")
    assert one["importation_probability_mean"].to_list() == pytest.approx(
        [0.2, 0.2]
    )
    assert one["expected_cases_mean"].to_list() == pytest.approx([10.0, 5.0])
