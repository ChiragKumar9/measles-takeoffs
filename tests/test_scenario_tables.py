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


# --- a seeding that differs by year ---------------------------------------------


def seeding_by_year(year):
    """Every county is seeded with probability 1 and no imports in 2026, and
    with probability 0.5 and 10 imports in 2027."""
    if year == 2026:
        return jnp.full((3, 4), 1.0), jnp.zeros((3, 4))
    return jnp.full((3, 4), 0.5), jnp.full((3, 4), 10.0)


def test_the_tables_take_the_importation_draws_of_each_year_from_a_function():
    """County 01 has 10 cases without an intervention and 5 under the ban
    (times the probability, plus the imports): 2026 5 against 10, -50%; 2027
    2.5 + 10 = 12.5 against 5 + 10 = 15, -16.67%; since 2026 (5 + 12.5) /
    (10 + 15) - 1 = -30%."""
    args = intervention_args()
    args["importation_samples"] = seeding_by_year
    args["importation_count_samples"] = None
    out = st.county_intervention_effects(locations=LOCATIONS, **args)
    ban = out.filter(
        (pl.col("fips") == "01") & (pl.col("intervention") == "Ban")
    ).sort("year")
    assert ban["pct_change_mean"].to_list() == pytest.approx([-50.0, -100 / 6])
    assert ban["cumulative_pct_change_mean"].to_list() == pytest.approx(
        [-50.0, -30.0]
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


# --- the strategies composed from the interventions that treat every county ---


def composed_inputs():
    """Two draws of three counties: the baseline's, and an intervention that
    changes the first two (not the third)."""
    baseline = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
    pkg = {
        "fips": ["a", "b", "c"],
        "predictions": jnp.array([[4.0, 12.0, 1.0], [30.0, 5.0, 1.0]]),
        "intervention_applied": [True, True, False],
    }
    return baseline, pkg


def test_a_composed_county_has_its_share_of_the_signed_effect():
    """County a: draw 1 10 + 0.5 * (4 - 10) = 7; draw 2 20 + 0.5 * (30 - 20)
    = 25 (more than the baseline: not clamped). County b (share 1): 12 and 5.
    County c (share 0): the baseline."""
    baseline, pkg = composed_inputs()
    out = st.composed_package(baseline, pkg, shares=np.array([0.5, 1.0, 0.0]))
    assert np.asarray(out["predictions"]).tolist() == [
        [7.0, 12.0, 10.0],
        [25.0, 5.0, 20.0],
    ]
    assert out["intervention_applied"] == [True, True, False]
    assert out["fips"] == ["a", "b", "c"]


def test_a_composed_package_without_shares_treats_the_intervened_whole():
    baseline, pkg = composed_inputs()
    out = st.composed_package(baseline, pkg)
    # the third county is not intervened: the baseline's draws, not the
    # intervention's own (1 and 1)
    assert np.asarray(out["predictions"]).tolist() == [
        [4.0, 12.0, 10.0],
        [30.0, 5.0, 20.0],
    ]


def loaders(years_apart=False):
    """Loaders of one intervention that changes county a only; the probability
    of an import is 0.5 and one import is expected in every county."""
    baseline = jnp.array([[10.0, 10.0], [20.0, 20.0]])
    pkg = {
        "fips": ["a", "b"],
        "predictions": jnp.array([[4.0, 12.0], [30.0, 5.0]]),
        "intervention_applied": [True, False],
    }
    return (
        lambda scenario, year: baseline,
        lambda intervention, scenario, year: pkg,
        lambda year: (np.full((2, 2), 0.5), np.ones((2, 2))),
    )


def test_cases_averted_by_year_are_the_signed_difference_times_the_probability():
    """Draw 1 of county a: (10 - 4) * 0.5 = 3; draw 2: (20 - 30) * 0.5 = -5
    (more cases than the baseline: negative, not clamped). County b is not
    intervened: 0. The baseline's cases
    are 10 * 0.5 + 1 = 6 and 20 * 0.5 + 1 = 11."""
    load_baseline, load_intervention, importation = loaders()
    out = list(
        st.averted_cases_by_year(
            load_baseline,
            load_intervention,
            "baseline",
            "x",
            [2027, 2028],
            importation,
            ["a", "b"],
        )
    )
    assert [year for year, _, _ in out] == [2027, 2028]
    _, averted, baseline_cases = out[0]
    assert averted.tolist() == [[3.0, 0.0], [-5.0, 0.0]]
    assert baseline_cases.tolist() == [[6.0, 6.0], [11.0, 11.0]]


def test_cumulative_averted_adds_the_years():
    load_baseline, load_intervention, importation = loaders()
    averted, baseline_total = st.cumulative_averted(
        load_baseline,
        load_intervention,
        "baseline",
        "x",
        [2027, 2028],
        importation,
        ["a", "b"],
    )
    assert averted.tolist() == [[6.0, 0.0], [-10.0, 0.0]]
    # two years of 6 + 6 and 11 + 11 baseline cases
    assert baseline_total.tolist() == [24.0, 44.0]


def test_a_refused_intervention_has_to_project_the_baselines_counties():
    load_baseline, load_intervention, importation = loaders()
    with pytest.raises(ValueError):
        list(
            st.averted_cases_by_year(
                load_baseline,
                load_intervention,
                "baseline",
                "x",
                [2027],
                importation,
                ["a", "other"],
            )
        )


def test_effects_of_units_sum_the_counties_of_each_unit():
    averted = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert st.effects_of_units(averted, [[0], [1, 2]]).tolist() == [
        [1.0, 5.0],
        [4.0, 11.0],
    ]


def test_the_spend_curve_adds_whole_units_then_part_of_the_next():
    """Costs 10, 20, 30 (total 60), effects 1, 2, 3: at 5 doses half of the
    first unit (0.5); at 10 the first unit; at 20 the first and half of the
    second (1 + 1); at 30 the first two (3); at 60 all (6); beyond, NaN."""
    effects = np.array([[1.0, 2.0, 3.0]])
    out = st.spend_curve(
        effects, [10.0, 20.0, 30.0], [5, 10, 20, 30, 60, 70], False
    )
    assert out[0, :5].tolist() == pytest.approx([0.5, 1.0, 2.0, 3.0, 6.0])
    assert np.isnan(out[0, 5])


def test_the_spend_curve_of_whole_units_steps_when_a_unit_is_paid_for():
    effects = np.array([[1.0, 2.0, 3.0]])
    out = st.spend_curve(
        effects, [10.0, 20.0, 30.0], [5, 10, 29, 30, 60], True
    )
    assert out[0].tolist() == [0.0, 1.0, 1.0, 3.0, 6.0]


def test_the_spend_curve_leaves_out_units_that_cost_nothing():
    effects = np.array([[5.0, 7.0]])
    out = st.spend_curve(effects, [0.0, 10.0], [5, 10], False)
    assert out[0].tolist() == pytest.approx([3.5, 7.0])


def strategy_inputs():
    load_baseline, load_intervention, importation = loaders()
    return dict(
        scenario="baseline",
        future_years=[2027, 2028],
        load_baseline=load_baseline,
        load_intervention=load_intervention,
        load_coverage_change=lambda base, scenario, year: {
            "a": 10.0,
            "b": 0.0,
        },
        importation=importation,
        baseline_fips=["a", "b"],
        locations=pl.DataFrame(
            {
                "fips": ["a", "b"],
                "state": ["X", "Y"],
                "kindergarten_cohort": [100.0, 50.0],
            }
        ),
        scenario_label="Baseline",
    )


def test_strategy_effects_percent_doses_and_efficiency():
    """A strategy that treats county a whole averts 3 of the 12 cases of draw
    1 (25%) each year and -5 of the 22 of draw 2 (the intervention's 30 is
    above the baseline's 20: negative, not clamped), so the median of the two
    draws is (25 - 22.73) / 2 = 1.14%.
    County a costs 2 doses * 100 children * 10 points / 100 = 20 doses a
    year, half of it 10; two years 40. The cases averted since the first
    year are 6 and -10 in the two draws: per 10,000 doses 6 / 40 * 10,000 =
    1,500 and -2,500, median -500."""
    strategies = [
        {"label": "whole", "budget": "b", "base": "x", "shares": [1.0, 0.0]},
        {"label": "half", "budget": "b", "base": "x", "shares": [0.5, 0.0]},
    ]
    national, states = st.strategy_effects(strategies, **strategy_inputs())
    assert national.height == 4 and states.height == 8
    whole = national.filter(
        (pl.col("strategy") == "whole") & (pl.col("year") == 2028)
    ).row(0, named=True)
    assert whole["pct_averted_median"] == pytest.approx((25 - 500 / 22) / 2)
    assert whole["cumulative_pct_averted_median"] == pytest.approx(
        (25 - 1000 / 44) / 2
    )
    assert (whole["doses"], whole["cumulative_doses"]) == (20.0, 40.0)
    assert whole["counties_treated"] == 1
    assert whole["cumulative_cases_averted_per_10k_doses_median"] == (
        pytest.approx(-500.0)
    )
    half = national.filter(
        (pl.col("strategy") == "half") & (pl.col("year") == 2027)
    ).row(0, named=True)
    assert half["doses"] == 10.0
    assert half["cases_averted_median"] == pytest.approx(
        -0.5
    )  # (1.5 - 2.5) / 2


def test_strategy_effects_by_state():
    """State X is county a alone: 3 of its 6 cases averted in draw 1 (50%)
    and -5 of its 11 in draw 2 (-45.45%), median 2.27%; state Y has no averted
    cases."""
    strategies = [
        {"label": "whole", "budget": "b", "base": "x", "shares": [1.0, 0.0]}
    ]
    _, states = st.strategy_effects(strategies, **strategy_inputs())
    x = states.filter((pl.col("state") == "X") & (pl.col("year") == 2027)).row(
        0, named=True
    )
    y = states.filter((pl.col("state") == "Y") & (pl.col("year") == 2027)).row(
        0, named=True
    )
    assert x["pct_averted_median"] == pytest.approx((50 - 500 / 11) / 2)
    assert y["pct_averted_median"] == 0.0
    assert (x["doses"], y["doses"]) == (20.0, 0.0)


def test_a_strategy_with_counties_of_its_own_in_each_draw_gives_the_means_of_the_draws():
    """Draw 1 treats county a (3 of the 12 cases averted, 20 doses) and draw 2 treats county b (nothing
    averted, no doses): 25% and 0% a year, median 12.5%; the doses and the counties treated are the means
    over the draws (10 and 1); state X is 50% and 0%, median 25%."""
    per_draw = np.array([[1.0, 0.0], [0.0, 1.0]])
    strategies = [
        {"label": "random", "budget": "b", "base": "x", "shares": per_draw},
        {"label": "whole", "budget": "b", "base": "x", "shares": [1.0, 0.0]},
        # the same counties in both draws: the same as the strategy with the counties given once
        {
            "label": "same",
            "budget": "b",
            "base": "x",
            "shares": np.array([[1.0, 0.0], [1.0, 0.0]]),
        },
    ]
    national, states = st.strategy_effects(strategies, **strategy_inputs())

    def row(label, year):
        return national.filter(
            (pl.col("strategy") == label) & (pl.col("year") == year)
        ).row(0, named=True)

    random = row("random", 2027)
    assert random["pct_averted_median"] == pytest.approx(12.5)
    assert (random["doses"], random["counties_treated"]) == (10.0, 1)
    assert row("random", 2028)[
        "cumulative_pct_averted_median"
    ] == pytest.approx(12.5)
    assert row("random", 2028)["cumulative_doses"] == 20.0
    for column in (
        "pct_averted_median",
        "cumulative_pct_averted_median",
        "doses",
        "cumulative_doses",
        "counties_treated",
    ):
        assert row("same", 2028)[column] == pytest.approx(
            row("whole", 2028)[column]
        )
    x = states.filter(
        (pl.col("strategy") == "random")
        & (pl.col("state") == "X")
        & (pl.col("year") == 2027)
    ).row(0, named=True)
    assert x["pct_averted_median"] == pytest.approx(25.0)
    assert x["doses"] == 10.0
