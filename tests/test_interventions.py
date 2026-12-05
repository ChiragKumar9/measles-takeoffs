"""The vaccination rows after an intervention (outbreak_size.interventions)."""

import polars as pl
import pytest

from outbreak_size.interventions import (
    FEATURE_COLS,
    base_file_name,
    build_projection_rows,
    change_summary,
    costs_file_name,
    coverage_change_fit,
    coverage_gain,
    coverage_gain_to,
    lowest_coverage_order,
    national_dose_budgets,
    nme_county_order,
    nme_state_order,
    previous_outbreak_order,
    raise_coverage,
    raise_to,
    risk_county_order,
    risk_state_order,
    state_coverage_changes,
    states_with_exemptions,
    top_exemption_states,
    walk_ranked_list,
)

FIPS = ["01001", "01003", "01005", "01007"]


def scenario_rows():
    """A scenario year: four counties, every feature column the same
    number (the county's index + 1) so that edited values stand out."""
    return pl.DataFrame(
        {"fips": FIPS, "state": ["A", "A", "B", "B"]}
        | {col: [float(i + 1) for i in range(4)] for col in FEATURE_COLS}
    )


def intervention_base(applied):
    """The intervention's starting rows: its 2026 values (every feature column
    set to 50 + the county's index) and the change an intervention that is
    undone later makes (a coverage change of +4 and an exemption change of
    -2)."""
    return pl.DataFrame(
        {
            "fips": FIPS,
            "intervention_applied": [f in applied for f in FIPS],
            "mmr_cov_delta": [4.0] * 4,
            "nme_delta": [-2.0] * 4,
        }
        | {col: [50.0 + i for i in range(4)] for col in FEATURE_COLS}
    )


def test_a_delta_intervention_adds_the_change_to_the_intervened_counties_only():
    rows = build_projection_rows(
        scenario_rows(),
        intervention_base({"01003", "01005"}),
        "improve_all_5pp_resume",
    )
    assert rows["estimated_mmr_cov"].to_list() == [1.0, 2.0 + 4, 3.0 + 4, 4.0]
    assert rows["nonmed_exempt_pct"].to_list() == [1.0, 2.0 - 2, 3.0 - 2, 4.0]
    assert rows["intervention_applied"].to_list() == [False, True, True, False]


def test_a_delta_intervention_keeps_the_other_columns():
    rows = build_projection_rows(
        scenario_rows(), intervention_base({"01003"}), "improve_all_5pp_resume"
    )
    assert rows["med_exempt_pct"].to_list() == [1.0, 2.0, 3.0, 4.0]
    assert rows["log_income"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_a_delta_intervention_stays_within_0_and_100():
    base = intervention_base({"01001", "01003"}).with_columns(
        mmr_cov_delta=pl.Series([200.0, 0.0, 0.0, 0.0]),
        nme_delta=pl.Series([0.0, -50.0, 0.0, 0.0]),
    )
    rows = build_projection_rows(
        scenario_rows(), base, "improve_all_5pp_resume"
    )
    assert rows["estimated_mmr_cov"][0] == 100.0
    assert rows["nonmed_exempt_pct"][1] == 0.0


@pytest.mark.parametrize("intervention", ["ban_top_risk_states", "improve_x"])
def test_other_interventions_keep_the_better_vaccination_values_of_the_intervened_counties(
    intervention,
):
    # the frozen values of 01005 and 01007 are 52 and 53 in every column; the
    # scenario's are 3 and 4: the higher coverage is kept (the frozen one), the
    # lower exemption rates are the scenario's, and the demographic columns
    # are the scenario's too
    rows = build_projection_rows(
        scenario_rows(), intervention_base({"01005", "01007"}), intervention
    )
    assert rows["estimated_mmr_cov"].to_list() == [1.0, 2.0, 52.0, 53.0]
    for col in FEATURE_COLS[1:]:
        assert rows[col].to_list() == [1.0, 2.0, 3.0, 4.0], col


def test_worsening_exemptions_stay_at_their_frozen_value_in_intervened_counties():
    # the scenario's exemption rates (60 and 70) are above the frozen ones
    # (52 and 53): the intervened counties keep the frozen, lower rates
    scenario = scenario_rows().with_columns(
        nonmed_exempt_pct=pl.Series([1.0, 2.0, 60.0, 70.0]),
        med_exempt_pct=pl.Series([1.0, 2.0, 60.0, 70.0]),
    )
    rows = build_projection_rows(
        scenario, intervention_base({"01005", "01007"}), "improve_x"
    )
    assert rows["nonmed_exempt_pct"].to_list() == [1.0, 2.0, 52.0, 53.0]
    assert rows["med_exempt_pct"].to_list() == [1.0, 2.0, 52.0, 53.0]


def test_an_improving_scenario_keeps_its_higher_coverage_in_intervened_counties():
    # frozen coverage of 01005 and 01007 is 52 and 53: the scenario's 60 passes
    # the first but not the second; the coverage takes the higher value (the
    # exemption rates, 3 and 4 in the scenario, the lower)
    scenario = scenario_rows().with_columns(
        estimated_mmr_cov=pl.Series([1.0, 2.0, 60.0, 4.0]),
    )
    rows = build_projection_rows(
        scenario, intervention_base({"01005", "01007"}), "ban_top_risk_states"
    )
    assert rows["estimated_mmr_cov"].to_list() == [1.0, 2.0, 60.0, 53.0]
    assert rows["nonmed_exempt_pct"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_rows_stay_in_the_order_of_the_scenario_file():
    # the baseline's spatial effects are reused by position
    scenario = scenario_rows().reverse()
    rows = build_projection_rows(
        scenario, intervention_base({"01005"}), "ban_top_risk_states"
    )
    assert rows["fips"].to_list() == FIPS[::-1]
    assert rows["estimated_mmr_cov"].to_list() == [4.0, 52.0, 2.0, 1.0]


def test_no_intervened_county_changes_nothing():
    for name in ("improve_all_5pp_resume", "ban_top_risk_states"):
        rows = build_projection_rows(
            scenario_rows(), intervention_base(set()), name
        )
        assert rows.drop("intervention_applied").equals(scenario_rows())
        assert not rows["intervention_applied"].any()


# --- coverage change after a ban ---------------------------------------------

BAN_YEAR = 2016
NME_RATES = [1.0, 2.0, 3.0, 4.0, 6.0]


def coverage_change_rows(
    state="A", slope=0.5, intercept=1.0, ban_year=BAN_YEAR
):
    """Five counties observed in the year before a ban and in the two years
    after it. Coverage is 90 before the ban. A county's change after the ban
    is exactly slope * (its NME rate) + intercept in the ban year, twice that
    one year after, and three times that two years after."""
    rows = []
    for i, nme in enumerate(NME_RATES):
        fips = f"0100{i + 1}"
        change = slope * nme + intercept
        for k, year in enumerate(
            [ban_year - 1, ban_year, ban_year + 1, ban_year + 2]
        ):
            rows.append(
                {
                    "state": state,
                    "year": year,
                    "county": f"County {i + 1}",
                    "fips": fips,
                    "nonmed_exempt_pct": nme,
                    "estimated_mmr_cov": 90.0 + k * change,
                }
            )
    return pl.DataFrame(rows)


def test_state_coverage_changes_hand_computed():
    """County 1 (NME 1): change 0.5 * 1 + 1 = 1.5 in the ban year, 3.0 a year
    later and 4.5 two years later; county 5 (NME 6): 4.0, 8.0 and 12.0."""
    out = state_coverage_changes(coverage_change_rows(), "A", BAN_YEAR)
    assert out.height == 5
    assert out["nonmed_exempt_pct"].to_list() == NME_RATES
    for col, county_1, county_5 in (
        ("estimated_mmr_cov_change_policy_year", 1.5, 4.0),
        ("estimated_mmr_cov_change_1yr", 3.0, 8.0),
        ("estimated_mmr_cov_change_2yr", 4.5, 12.0),
    ):
        assert out[col][0] == pytest.approx(county_1)
        assert out[col][4] == pytest.approx(county_5)


def test_state_coverage_changes_uses_only_that_state():
    """Another state's rows (even with the same fips) are not matched in."""
    other = coverage_change_rows(state="B", slope=9.0, intercept=9.0)
    both = pl.concat([coverage_change_rows(), other])
    assert state_coverage_changes(both, "A", BAN_YEAR).equals(
        state_coverage_changes(coverage_change_rows(), "A", BAN_YEAR)
    )


def test_state_coverage_changes_missing_later_county_is_null():
    """A county absent in a later year has a null change there, not a
    change measured against the wrong county."""
    rows = coverage_change_rows().filter(
        ~((pl.col("fips") == "01002") & (pl.col("year") == BAN_YEAR + 1))
    )
    out = state_coverage_changes(rows, "A", BAN_YEAR)
    assert out.height == 5
    assert out["estimated_mmr_cov_change_1yr"].null_count() == 1
    assert out["estimated_mmr_cov_change_1yr"][1] is None
    assert out["estimated_mmr_cov_change_policy_year"].null_count() == 0


def test_state_coverage_changes_keeps_year_before_ban_order():
    rows = coverage_change_rows()
    flipped = pl.concat(
        [rows.filter(pl.col("year") != BAN_YEAR - 1)]
        + [rows.filter(pl.col("year") == BAN_YEAR - 1).reverse()]
    )
    out = state_coverage_changes(flipped, "A", BAN_YEAR)
    assert out["fips"].to_list() == [f"0100{i}" for i in (5, 4, 3, 2, 1)]


@pytest.mark.parametrize("year", [BAN_YEAR - 1, BAN_YEAR, BAN_YEAR + 2])
def test_state_coverage_changes_rejects_repeated_fips(year):
    rows = coverage_change_rows()
    repeated = pl.concat([rows, rows.filter(pl.col("year") == year).head(1)])
    with pytest.raises(ValueError, match="one non-null fips"):
        state_coverage_changes(repeated, "A", BAN_YEAR)


def test_state_coverage_changes_rejects_null_fips():
    rows = coverage_change_rows().with_columns(
        fips=pl.when(
            (pl.col("year") == BAN_YEAR) & (pl.col("fips") == "01001")
        )
        .then(None)
        .otherwise(pl.col("fips"))
    )
    with pytest.raises(ValueError, match="one non-null fips"):
        state_coverage_changes(rows, "A", BAN_YEAR)


@pytest.mark.parametrize(
    "col, dtype",
    [
        ("fips", pl.Int64),
        ("nonmed_exempt_pct", pl.Float32),
        ("estimated_mmr_cov", pl.Int64),
    ],
)
def test_state_coverage_changes_rejects_wrong_dtype(col, dtype):
    """An integer fips would lose its leading zero, and the percentages must
    be floats, so a reader that gets these wrong is rejected."""
    rows = coverage_change_rows()
    if col == "fips":
        rows = rows.with_columns(pl.col("fips").str.to_integer())
    else:
        rows = rows.with_columns(pl.col(col).cast(dtype))
    with pytest.raises(ValueError, match=col):
        state_coverage_changes(rows, "A", BAN_YEAR)


def test_coverage_change_fit_recovers_exact_line():
    """When every county follows change = 0.5 * NME + 1 exactly, the
    Theil-Sen line is that line, and the 95% interval contains the slope."""
    changes = state_coverage_changes(coverage_change_rows(), "A", BAN_YEAR)
    slope, intercept, lower, upper = coverage_change_fit(
        changes, "estimated_mmr_cov_change_policy_year"
    )
    assert slope == pytest.approx(0.5)
    assert intercept == pytest.approx(1.0)
    assert lower <= slope <= upper
    # a year later every change is twice as large
    slope, intercept, *_ = coverage_change_fit(
        changes, "estimated_mmr_cov_change_1yr"
    )
    assert (slope, intercept) == pytest.approx((1.0, 2.0))


def test_coverage_change_fit_leaves_out_null_changes():
    """A county with no later row does not enter the fit (an outlier whose
    change is null would otherwise move the line)."""
    rows = coverage_change_rows()
    odd = rows.filter(pl.col("fips") == "01005").with_columns(
        estimated_mmr_cov=pl.when(pl.col("year") == BAN_YEAR + 1)
        .then(None)
        .otherwise(pl.col("estimated_mmr_cov"))
    )
    changes = state_coverage_changes(
        pl.concat([rows.filter(pl.col("fips") != "01005"), odd]),
        "A",
        BAN_YEAR,
    )
    slope, intercept, *_ = coverage_change_fit(
        changes, "estimated_mmr_cov_change_1yr"
    )
    assert (slope, intercept) == pytest.approx((1.0, 2.0))


def test_coverage_change_fit_ignores_the_order_of_the_states():
    """The pooled line is the same whichever state is listed first, so
    the scripts that list the four ban states in different orders agree."""
    states = {"A": 2016, "B": 2019, "C": 2021}
    rows = {
        "A": coverage_change_rows("A", 0.5, 1.0, 2016),
        "B": coverage_change_rows("B", 0.8, 0.2, 2019),
        "C": coverage_change_rows("C", 0.3, 2.0, 2021),
    }
    # the counties of B and C get other NME rates, and C drops one county
    # in the later years, so that the pooled data are not a perfect line
    rows["B"] = rows["B"].with_columns(
        nonmed_exempt_pct=pl.col("nonmed_exempt_pct") + 0.5
    )
    rows["C"] = rows["C"].filter(
        ~((pl.col("fips") == "01003") & (pl.col("year") > 2021))
    )
    fits = []
    for order in (["A", "B", "C"], ["C", "A", "B"], ["B", "C", "A"]):
        pooled = pl.concat(
            [state_coverage_changes(rows[s], s, states[s]) for s in order]
        )
        fits.append(
            tuple(coverage_change_fit(pooled, "estimated_mmr_cov_change_1yr"))
        )
    assert fits[0] == fits[1] == fits[2]


# --- the interventions of the policy scenarios --------------------------------


def policy_base(rows):
    """rows: (fips, state, county, coverage, nonmedical exemption rate)"""
    return pl.DataFrame(
        rows,
        schema={
            "fips": pl.String,
            "state": pl.String,
            "county": pl.String,
            "estimated_mmr_cov": pl.Float64,
            "nonmed_exempt_pct": pl.Float64,
        },
        orient="row",
    )


def test_states_with_exemptions_leaves_out_banned_and_exemption_free_states():
    base = policy_base(
        [
            ("1", "CA", "a", 90.0, 5.0),  # banned
            ("2", "TX", "b", 90.0, 0.0),  # no exemptions anywhere
            ("3", "TX", "c", 90.0, 0.0),
            ("4", "OH", "d", 90.0, 0.0),
            ("5", "OH", "e", 90.0, 2.0),  # one county with exemptions
        ]
    )
    assert states_with_exemptions(base, ["CA"]) == ["OH"]


def test_top_exemption_states_weights_counties_by_children_under_5():
    """A state's rate is its counties' rates weighted by their number of
    children under 5 (population times the fraction under 5). The children are
    A 100 and 100, B 100 and 300, C 500: A has (10 * 100 + 0 * 100) / 200 = 5;
    B has (8 * 100 + 0 * 300) / 400 = 2; C has 3. An unweighted average would
    put B (4) above C (3), so the order tells the two apart."""
    base = pl.DataFrame(
        {
            "state": ["A", "A", "B", "B", "C"],
            "nonmed_exempt_pct": [10.0, 0.0, 8.0, 0.0, 3.0],
            "pop": [1000.0, 1000.0, 1000.0, 3000.0, 5000.0],
            "fraction_under_5": [0.1] * 5,
        }
    )
    assert top_exemption_states(base, 3) == ["A", "C", "B"]
    assert top_exemption_states(base, 1) == ["A"]


def risk_problem():
    """Twenty counties, ranks 1 to 20 (20 the highest risk). The two highest
    are in a banned state, the third has no exemptions."""
    fips = [f"{i:02d}" for i in range(1, 21)]
    risk = pl.DataFrame(
        {
            "fips": fips,
            "unconditioned_count_rank": [float(i) for i in range(1, 21)],
        }
    )
    base = pl.DataFrame(
        {
            "fips": fips,
            "state": ["CA" if i >= 19 else "TX" for i in range(1, 21)],
            "nonmed_exempt_pct": [
                0.0 if i == 18 else 1.0 for i in range(1, 21)
            ],
        }
    )
    return risk, base


def test_risk_counties_skip_banned_and_exemption_free_counties_highest_first():
    risk, base = risk_problem()
    order = risk_county_order(risk, base, ["CA"])
    # not the 2 banned counties (19, 20) or the one with 0% (18): 17 remain
    assert len(order) == 17
    assert order[:3] == ["17", "16", "15"] and order[-1] == "01"


def test_risk_counties_of_a_campaign_list_every_county():
    risk, base = risk_problem()
    order = risk_county_order(risk, base, ["CA"], ban_eligible_only=False)
    # all 20 counties, the banned (19, 20) and exemption-free (18) ones too
    assert len(order) == 20 and set(order) == set(base["fips"].to_list())
    assert order[:3] == ["20", "19", "18"] and order[-1] == "01"


def test_risk_counties_with_the_same_rank_are_ordered_by_fips():
    risk = pl.DataFrame(
        {"fips": ["03", "01", "02"], "unconditioned_count_rank": [5.0] * 3}
    )
    base = pl.DataFrame(
        {
            "fips": ["03", "01", "02"],
            "state": ["TX"] * 3,
            "nonmed_exempt_pct": [1.0] * 3,
        }
    )
    assert risk_county_order(risk, base, []) == ["01", "02", "03"]


def test_risk_counties_can_be_ordered_by_another_rank_column_ties_by_fips():
    # the count rank puts "03" first, the incidence rank "02" (tied with "01")
    risk = pl.DataFrame(
        {
            "fips": ["03", "01", "02"],
            "unconditioned_count_rank": [9.0, 2.0, 5.0],
            "unconditioned_incidence_rank": [1.0, 7.0, 7.0],
        }
    )
    base = pl.DataFrame(
        {
            "fips": ["03", "01", "02"],
            "state": ["TX"] * 3,
            "nonmed_exempt_pct": [1.0] * 3,
        }
    )
    assert risk_county_order(risk, base, []) == ["03", "02", "01"]
    assert risk_county_order(
        risk, base, [], "unconditioned_incidence_rank"
    ) == ["01", "02", "03"]


def test_nme_counties_skip_banned_states_and_zero_rates_highest_rate_first():
    base = pl.DataFrame(
        {
            "fips": ["05", "02", "03", "01", "04"],
            "state": ["CA", "TX", "TX", "TX", "OH"],
            "nonmed_exempt_pct": [9.0, 3.0, 7.0, 3.0, 0.0],
        }
    )
    # CA is banned, OH has no exemptions; 03 first, then 01 and 02 tied (by fips)
    assert nme_county_order(base, ["CA"]) == ["03", "01", "02"]


def test_risk_states_are_the_eligible_ones_highest_rank_first_ties_by_name():
    base = policy_base(
        [
            ("1", "CA", "a", 90.0, 5.0),  # banned
            ("2", "TX", "b", 90.0, 0.0),  # no exemptions anywhere
            ("3", "OH", "c", 90.0, 2.0),
            ("4", "AZ", "d", 90.0, 2.0),
            ("5", "UT", "e", 90.0, 2.0),
        ]
    )
    state_risk = pl.DataFrame(
        {
            "state": ["CA", "TX", "OH", "AZ", "UT"],
            "unconditioned_risk_rank": [9.0, 8.0, 3.0, 3.0, 7.0],
        }
    )
    assert risk_state_order(state_risk, base, ["CA"]) == ["UT", "AZ", "OH"]


def test_nme_states_leave_out_banned_states_and_keep_the_weighted_order():
    base = pl.DataFrame(
        {
            "state": ["A", "A", "B", "B", "C"],
            "nonmed_exempt_pct": [10.0, 0.0, 8.0, 0.0, 3.0],
            "pop": [1000.0, 1000.0, 1000.0, 3000.0, 5000.0],
            "fraction_under_5": [0.1] * 5,
        }
    )
    # the weighted rates of test_top_exemption_states: A 5, B 2, C 3
    assert nme_state_order(base, []) == ["A", "C", "B"]
    assert nme_state_order(base, ["A"]) == ["C", "B"]


def test_lowest_coverage_order_breaks_ties_by_fips():
    base = policy_base(
        [
            ("3", "A", "c", 80.0, 1.0),
            ("1", "A", "a", 90.0, 1.0),
            ("2", "A", "b", 80.0, 1.0),
        ]
    )
    assert lowest_coverage_order(base) == ["2", "3", "1"]


def test_previous_outbreaks_are_counties_with_3_cases_in_a_year_most_first():
    """The threshold counts a single year and is inclusive; a county with no
    fips gets it from its name (Autauga, Alabama is 01001); a row naming no
    single county is left out, and so is a county that is not in `fips`;
    the highest number of cases in a year comes first, ties by fips."""
    cases = pl.DataFrame(
        {
            "county": ["x", "x", "y", "Autauga", "z", "A, B", "w"],
            "state": ["A", "A", "A", "Alabama", "A", "Alabama", "A"],
            "fips": ["01005", "01005", "01003", None, "01007", None, "01009"],
            "cases": [3, 3, 2, 4, 9, 7, 3],
        }
    )
    fips = ["01001", "01003", "01005", "01007"]
    assert previous_outbreak_order(cases, fips) == ["01007", "01001", "01005"]
    assert previous_outbreak_order(cases, fips, min_cases=2) == [
        "01007",
        "01001",
        "01005",
        "01003",
    ]


def test_previous_outbreaks_can_be_ordered_by_cases_per_person_ties_by_fips():
    """01007 has the most cases (9) but 10,000 people: 9e-4 per person; 01001
    has 4 cases in 1,000 people: 4e-3; 01003 and 01005 have 3 in 1,000: 3e-3."""
    cases = pl.DataFrame(
        {
            "county": ["a", "b", "c", "d"],
            "state": ["A"] * 4,
            "fips": ["01007", "01001", "01005", "01003"],
            "cases": [9, 4, 3, 3],
        }
    )
    fips = ["01001", "01003", "01005", "01007"]
    population = {
        "01001": 1000.0,
        "01003": 1000.0,
        "01005": 1000.0,
        "01007": 10000.0,
    }
    assert previous_outbreak_order(cases, fips) == [
        "01007",
        "01001",
        "01003",
        "01005",
    ]
    # per person: 01001 (4e-3), then 01003 and 01005 tied (3e-3, by fips), then 01007
    assert previous_outbreak_order(cases, fips, population=population) == [
        "01001",
        "01003",
        "01005",
        "01007",
    ]


def test_national_dose_budgets_are_two_doses_per_child_of_the_share():
    """cohort 100 + 300 = 400 children; 10% of them = 40 children; +5 points
    for them = 2 children, 2 doses each = 4 doses; +1 point = 0.8."""
    budgets = national_dose_budgets([100, 300], points=(1, 5), share=0.1)
    assert budgets == pytest.approx({1: 0.8, 5: 4.0})


def test_coverage_gains_stay_within_100():
    assert list(coverage_gain([50.0, 98.0, 100.0], 5.0)) == [5.0, 2.0, 0.0]
    assert list(coverage_gain_to([50.0, 95.0, 99.0], 95.0)) == [45.0, 0.0, 0.0]


def test_walk_treats_whole_units_then_part_of_the_next_one():
    shares, spent = walk_ranked_list(
        ["a", "b", "c"], {"a": 10.0, "b": 20.0, "c": 30.0}, 40.0, False
    )
    assert shares == {"a": 1.0, "b": 1.0, "c": pytest.approx(10 / 30)}
    assert spent == 40.0


def test_walk_with_whole_units_stops_before_the_unit_that_does_not_fit():
    shares, spent = walk_ranked_list(
        ["a", "b", "c"], {"a": 10.0, "b": 20.0, "c": 30.0}, 40.0, True
    )
    assert shares == {"a": 1.0, "b": 1.0}
    assert spent == 30.0
    assert walk_ranked_list(["a"], {"a": 10.0}, 5.0, True) == ({}, 0.0)


def test_walk_skips_free_units_and_never_records_a_zero_share():
    shares, spent = walk_ranked_list(
        ["free", "a", "b"], {"free": 0.0, "a": 10.0, "b": 5.0}, 10.0, False
    )
    # the budget is spent exactly by a: b gets no (zero) share
    assert shares == {"a": 1.0}
    assert spent == 10.0


def test_walk_spends_less_when_the_list_runs_out():
    shares, spent = walk_ranked_list(
        ["a", "b"], {"a": 1.0, "b": 2.0}, 100.0, False
    )
    assert shares == {"a": 1.0, "b": 1.0}
    assert spent == 3.0


def test_raise_coverage_adds_points_within_0_and_100_to_the_targets():
    base = policy_base(
        [
            ("1", "A", "a", 90.0, 1.0),
            ("2", "A", "b", 98.0, 1.0),
            ("3", "A", "c", 50.0, 1.0),
        ]
    )
    out = raise_coverage(base, pl.col("fips").is_in(["1", "2"]), 5.0)
    assert out["estimated_mmr_cov"].to_list() == [95.0, 100.0, 50.0]
    assert out["intervention_applied"].to_list() == [True, True, False]
    assert out["nonmed_exempt_pct"].to_list() == [1.0, 1.0, 1.0]


def test_raise_to_lifts_only_the_coverage_below_the_level_of_the_targets():
    base = policy_base(
        [
            ("1", "A", "a", 90.0, 1.0),
            ("2", "A", "b", 97.0, 1.0),
            ("3", "A", "c", 50.0, 1.0),
        ]
    )
    out = raise_to(base, pl.col("fips").is_in(["1", "2"]), 95.0)
    assert out["estimated_mmr_cov"].to_list() == [95.0, 97.0, 50.0]
    assert out["intervention_applied"].to_list() == [True, True, False]


def summary_problem():
    """States X (counties a and b) and Y (c) are intervened, county d (state
    Z) is left alone."""
    base = policy_base(
        [
            ("1", "X", "a", 80.0, 5.0),
            ("2", "X", "b", 90.0, 3.0),
            ("3", "Y", "c", 70.0, 0.0),
            ("4", "Z", "d", 60.0, 2.0),
        ]
    )
    after = base.with_columns(
        estimated_mmr_cov=pl.Series([85.0, 93.0, 71.0, 60.0]),
        nonmed_exempt_pct=pl.Series([0.0, 0.0, 0.0, 2.0]),
        intervention_applied=pl.Series([True, True, True, False]),
    )
    return base, after


def test_change_summary_by_state_describes_the_intervened_counties():
    base, after = summary_problem()
    out = change_summary(after, base, by_state=True)
    # the state with the largest average coverage change first; Z was not
    # intervened
    assert out["state"].to_list() == ["X", "Y"]
    x = out.row(0, named=True)
    assert x["n_counties"] == 2
    assert x["avg_baseline_nme"] == 4.0
    assert x["avg_baseline_cov"] == 85.0
    assert x["avg_nme_change"] == -4.0
    assert x["avg_cov_change"] == 4.0  # (5 + 3) / 2
    assert (x["min_cov_change"], x["max_cov_change"]) == (3.0, 5.0)
    assert out.row(1, named=True)["avg_cov_change"] == 1.0


def test_change_summary_overall_is_one_row():
    base, after = summary_problem()
    out = change_summary(after, base, by_state=False)
    assert out.height == 1 and "state" not in out.columns
    row = out.row(0, named=True)
    assert row["n_counties"] == 3  # not county d
    assert row["avg_cov_change"] == 3.0  # (5 + 3 + 1) / 3
    assert (row["min_cov_change"], row["max_cov_change"]) == (1.0, 5.0)


def test_a_resume_variant_adds_the_change_to_the_scenario_values_of_the_intervened_counties():
    from outbreak_size.interventions import resume_name

    rows = build_projection_rows(
        scenario_rows(),
        intervention_base({"01003", "01005"}),
        resume_name("improve_all_5pp"),
    )
    # the scenario's coverage and exemption of every county, and the change of the
    # base (+4, -2) only where the intervention is applied: the scenario's trend
    # is not frozen
    assert rows["estimated_mmr_cov"].to_list() == [1.0, 2.0 + 4, 3.0 + 4, 4.0]
    assert rows["nonmed_exempt_pct"].to_list() == [1.0, 2.0 - 2, 3.0 - 2, 4.0]
    assert rows["intervention_applied"].to_list() == [False, True, True, False]


def test_with_deltas_is_the_change_an_intervention_makes():
    from outbreak_size.interventions import with_deltas

    before = intervention_base(set())
    after = before.with_columns(
        estimated_mmr_cov=pl.Series([50.0, 55.0, 52.0, 53.0]),
        nonmed_exempt_pct=pl.Series([50.0, 0.0, 52.0, 53.0]),
    )
    out = with_deltas(after, before)
    assert out["mmr_cov_delta"].to_list() == [0.0, 4.0, 0.0, 0.0]
    assert out["nme_delta"].to_list() == [0.0, -51.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        with_deltas(after.reverse(), before)


def test_the_bases_of_the_policy_analyses_are_resume_variants_run_where_they_are_needed():
    from outbreak_size.interventions import (
        BASELINE_ONLY_BASES,
        INTERVENTION_BASES,
        MAIN_BASES,
        PROPORTIONAL_BASES,
        RESUME_SUFFIX,
        SIZE_BASES,
    )

    # main: 3 campaigns that also lower the exemptions, and their uniform comparators (the same
    # increase everywhere) for the benchmark of 8 cases, for 10% of the residents and for the same
    # number of counties, in every scenario; the supplements, in the baseline scenario only: the
    # exemptions in proportion (the 3 campaigns) and the uniform comparators of 5% and 20% of the residents
    assert (len(MAIN_BASES), len(PROPORTIONAL_BASES), len(SIZE_BASES)) == (
        12,
        3,
        6,
    )
    assert (
        len(set(INTERVENTION_BASES))
        == len(INTERVENTION_BASES)
        == 2 + 12 + 3 + 6
    )
    for name in [*MAIN_BASES, *PROPORTIONAL_BASES]:
        assert name.endswith(RESUME_SUFFIX)
    assert not set(MAIN_BASES) & BASELINE_ONLY_BASES
    assert BASELINE_ONLY_BASES == {*PROPORTIONAL_BASES, *SIZE_BASES}


def test_a_campaign_raises_a_scenarios_own_coverage_by_the_points():
    # a scenario whose 2027 coverage is not the baseline's: the base of +5 pp is
    # built from the scenario's rows, so every county gains exactly 5 points
    # (kept within 100) over the scenario, whatever the baseline has
    scenario = scenario_rows().with_columns(
        estimated_mmr_cov=pl.Series([50.0, 80.0, 97.0, 100.0])
    )
    base = raise_coverage(scenario, pl.lit(True), 5.0)
    rows = build_projection_rows(scenario, base, "improve_all_5pp")
    gain = (
        rows["estimated_mmr_cov"] - scenario["estimated_mmr_cov"]
    ).to_list()
    assert gain == [5.0, 5.0, 3.0, 0.0]


def test_base_files_are_per_scenario_only_where_the_scenario_matters():
    from outbreak_size.interventions import campaign_name, comparator_name

    assert (
        base_file_name(campaign_name(5, "link"))
        == "intervention_base_link_improve_all_5pp_resume.csv"
    )
    assert (
        base_file_name(campaign_name(5, "link"), "targeted_worsening")
        == "intervention_base_link_improve_all_5pp_resume__targeted_worsening.csv"
    )
    assert (
        base_file_name(comparator_name(3, exemptions="link"), "no_change")
        == "intervention_base_link_uniform_pp_3pp_resume__no_change.csv"
    )
    # shared by every scenario, or run in the baseline only
    for name in [
        "no_intervention",
        campaign_name(5, "prop"),
    ]:
        assert (
            base_file_name(name, "no_change")
            == f"intervention_base_{name}.csv"
        )
    assert costs_file_name() == "intervention_county_costs.csv"
    assert (
        costs_file_name("no_change")
        == "intervention_county_costs__no_change.csv"
    )


def test_the_placebo_changes_nothing_in_any_scenario_year():
    from outbreak_size.interventions import PLACEBO, with_deltas

    scenario = scenario_rows().with_columns(
        estimated_mmr_cov=pl.Series([50.0, 80.0, 97.0, 100.0])
    )
    base = with_deltas(raise_coverage(scenario, pl.lit(True), 0.0), scenario)
    rows = build_projection_rows(scenario, base, PLACEBO)
    assert rows.drop("intervention_applied").equals(scenario)
    assert rows["intervention_applied"].all()
    assert (
        base_file_name(PLACEBO, "targeted_worsening")
        == f"intervention_base_{PLACEBO}.csv"
    )


# --- the strategies of the policy figure: whole units, uniform comparators, doses ---


def test_walk_whole_units_stops_at_the_prefix_closest_to_the_target():
    from outbreak_size.interventions import walk_whole_units

    residents = {"a": 40.0, "b": 30.0, "c": 20.0, "d": 10.0}
    # 40, 70, 90, 100: closest to 85 is 90 (the third), closest to 60 is 70
    assert walk_whole_units(["a", "b", "c", "d"], residents, 85) == [
        "a",
        "b",
        "c",
    ]
    assert walk_whole_units(["a", "b", "c", "d"], residents, 60) == ["a", "b"]
    # a tie (55 is as far from 40 as from 70) goes to fewer units
    assert walk_whole_units(["a", "b", "c", "d"], residents, 55) == ["a"]
    # always at least one unit, and never more than the list
    assert walk_whole_units(["a", "b"], residents, 0) == ["a"]
    assert walk_whole_units(["a", "b"], residents, 1e9) == ["a", "b"]


def test_a_state_that_overshoots_more_than_stopping_before_it_falls_short_is_dropped():
    from outbreak_size.interventions import walk_whole_units

    # target 100: after the first two states 70; the third (200) would reach 270,
    # 170 over, against 30 short without it -> stop before it, and do not go on
    # to the fourth state, although it would fit
    residents = {"s1": 50.0, "s2": 20.0, "s3": 200.0, "s4": 25.0}
    assert walk_whole_units(["s1", "s2", "s3", "s4"], residents, 100) == [
        "s1",
        "s2",
    ]
    # a crossing state that lands closer is taken: 70 + 25 = 95 vs 70
    residents["s3"] = 25.0
    assert walk_whole_units(["s1", "s2", "s3", "s4"], residents, 100) == [
        "s1",
        "s2",
        "s3",
    ]


def test_walk_whole_units_skips_units_with_nothing_to_treat():
    from outbreak_size.interventions import walk_whole_units

    residents = {"a": 0.0, "b": 10.0, "c": 0.0, "d": 10.0}
    assert walk_whole_units(["a", "b", "c", "d"], residents, 20) == ["b", "d"]
    assert walk_whole_units(["a", "c"], residents, 20) == []


def test_select_strategies_treats_whole_counties_and_whole_states():
    from outbreak_size.interventions import select_strategies

    fips = ["1", "2", "3", "4", "5", "6"]
    states = ["A", "A", "B", "B", "C", "C"]
    pop = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    open_ = [1, 1, 1, 0, 1, 1]  # county 4 cannot be treated
    measure = [p * o for p, o in zip(pop, open_)]
    shares = select_strategies(
        {"list": ["6", "5", "4", "3", "2", "1"]},
        {"states": ["B", "C", "A"]},
        fips,
        states,
        measure,
        target=110,
    )
    # the county list: 60, 110 -> exactly the target after two counties
    assert shares["list"].tolist() == [0, 0, 0, 0, 1, 1]
    # state B has 30 treatable residents (county 4 is closed), then C has 110: B alone
    # is 80 short of 110, B and C are 30 over -> take both; adding A (170) is 60 over
    assert shares["states"].tolist() == [
        0,
        0,
        1,
        0,
        1,
        1,
    ]  # county 4 is not treated


def test_the_same_number_of_counties_counts_each_open_county_once():
    from outbreak_size.interventions import select_strategies

    fips = ["1", "2", "3", "4", "5"]
    states = ["A", "A", "A", "B", "B"]
    open_ = [1.0, 0.0, 1.0, 1.0, 1.0]
    shares = select_strategies(
        {"list": ["2", "1", "3", "4", "5"]},
        {"states": ["A", "B"]},
        fips,
        states,
        open_,
        target=3,
    )
    assert shares["list"].tolist() == [
        1,
        0,
        1,
        1,
        0,
    ]  # the closed county 2 is skipped
    # state A has 2 open counties, B has 2: 2 is 1 away from 3, 4 is 1 away: the tie
    # goes to fewer states
    assert shares["states"].tolist() == [1, 0, 1, 0, 0]


def test_open_counties_have_a_coverage_below_99():
    from outbreak_size.interventions import open_counties

    assert open_counties([50.0, 98.99, 99.0, 100.0]).tolist() == [
        True,
        True,
        False,
        False,
    ]


def test_max_cases_in_a_year_is_the_most_in_one_year_zero_without_cases():
    from outbreak_size.interventions import max_cases_in_a_year

    cases = pl.DataFrame(
        {
            "county": ["x", "x", "y", "z"],
            "state": ["A", "A", "A", "B"],
            "fips": ["01001", "01001", "01003", "01005"],
            "cases": [3, 9, 4, 1],
        }
    )
    out = max_cases_in_a_year(cases, ["01001", "01003", "01005", "01007"])
    assert out.tolist() == [9.0, 4.0, 1.0, 0.0]


def test_the_resume_doses_of_a_capped_county_are_those_of_the_gain_it_gets():
    from outbreak_size.interventions import coverage_gain, resume_doses

    # county A: 1,000 children at 90%, county B at 98%; the scenario loses 0.5 points a year
    cohort = [1000.0, 1000.0]
    coverage = [[90.0, 98.0], [89.5, 97.5], [89.0, 97.0], [88.5, 96.5]]
    delta = coverage_gain(
        [90.0, 98.0], 5.0
    )  # +5 and +2 (B has 2 points of room)
    assert delta.tolist() == [5.0, 2.0]
    doses = resume_doses(cohort, coverage, delta)
    # A gains 5 points every year: 2 * 1000 * 5 / 100 = 100 doses; B ends each year
    # at the 100% it started the boost from... 98 + 2 = 100, 97.5 + 2 = 99.5 (a gain
    # of 2 points: 40 doses) and so on
    assert doses[:, 0].tolist() == [100.0] * 4
    assert doses[:, 1].tolist() == pytest.approx([40.0] * 4)


def test_a_10_point_boost_of_a_county_at_95_gains_and_costs_5_points():
    from outbreak_size.interventions import coverage_gain, resume_doses

    delta = coverage_gain([95.0], 10.0)
    assert delta.tolist() == [5.0]
    doses = resume_doses([500.0], [[95.0]], delta)
    assert doses[0, 0] == pytest.approx(2 * 500 * 5 / 100)


def test_the_uniform_pp_comparator_spends_exactly_the_doses_it_is_given():
    from outbreak_size.interventions import (
        coverage_gain,
        resume_doses,
        solve_uniform_pp,
    )

    cohort = [1000.0, 1000.0, 1000.0, 500.0]
    coverage = [[90.0, 98.0, 60.0, 99.5], [89.0, 97.0, 59.0, 99.0]]
    is_open = [True, True, True, False]  # the last county is closed
    # by hand at u = 5 points: counties A (room 10) and C (room 40) gain 5 points in
    # both years: 20 doses a point-year * 5 * 2 years = 200 each; B (98%, room 2)
    # gains 2 points each year: 20 * 2 * 2 = 80 -> 480 doses. Without the cap on B
    # the same u would cost 600, so the solver needs u = 5, not 4
    target = 480.0
    u = solve_uniform_pp(cohort, coverage, is_open, target)
    assert u == pytest.approx(5.0, rel=1e-9)
    delta = [
        coverage_gain(coverage[0], u)[i] if is_open[i] else 0.0
        for i in range(4)
    ]
    assert resume_doses(cohort, coverage, delta).sum() == pytest.approx(
        target, rel=1e-9
    )
    assert resume_doses(cohort, coverage, delta)[:, 3].sum() == 0.0
    assert solve_uniform_pp(cohort, coverage, is_open, 0.0) == 0.0
    with pytest.raises(ValueError):
        solve_uniform_pp(cohort, coverage, is_open, 1e9)


def test_the_proportional_nme_change_removes_the_share_of_the_exemption_the_gain_converts():
    import numpy as np

    from outbreak_size.interventions import proportional_nme_delta

    # 90% coverage, 4% exemptions: +5 points is half of the 10 points of room, so
    # half of the exemptions go (NME 4 -> 2)
    assert proportional_nme_delta([90.0], [4.0], [5.0]).tolist() == [-2.0]
    # all the room: all the exemptions; no room and no gain: 0 / 0 = 0, no change
    assert proportional_nme_delta([90.0], [4.0], [10.0]).tolist() == [-4.0]
    assert proportional_nme_delta([100.0], [0.0], [0.0]).tolist() == [0.0]
    # never below 0 even when the gain would exceed the room
    assert proportional_nme_delta([90.0], [4.0], [12.0]).tolist() == [-4.0]
    out = proportional_nme_delta([50.0, 90.0], [0.0, 3.0], [5.0, 0.0])
    assert np.allclose(out, 0.0)


def test_resume_base_of_a_campaign_is_the_old_campaign_rows_with_deltas():
    from outbreak_size.interventions import resume_base, with_deltas

    rows = scenario_rows().with_columns(
        estimated_mmr_cov=pl.Series([50.0, 80.0, 97.0, 100.0])
    )
    old = with_deltas(raise_coverage(rows, pl.lit(True), 5.0), rows)
    delta = coverage_gain(rows["estimated_mmr_cov"].to_numpy(), 5.0)
    new = resume_base(rows, delta, [True] * 4)
    assert new.equals(old)  # the same file, byte for byte
    assert new["mmr_cov_delta"].to_list() == [5.0, 5.0, 3.0, 0.0]


def test_resume_base_changes_the_exemption_rate_and_marks_the_treated_counties():
    from outbreak_size.interventions import resume_base

    rows = scenario_rows()
    out = resume_base(
        rows,
        [2.0, 0.0, 0.0, 0.0],
        [True, False, False, False],
        [-0.5, 0.0, 0.0, 0.0],
    )
    assert out["estimated_mmr_cov"].to_list()[0] == 3.0
    assert out["nonmed_exempt_pct"].to_list()[0] == 0.5
    assert out["mmr_cov_delta"].to_list() == [2.0, 0.0, 0.0, 0.0]
    assert out["nme_delta"].to_list() == [-0.5, 0.0, 0.0, 0.0]
    assert out["intervention_applied"].to_list() == [True, False, False, False]
    # and build_projection_rows adds the same deltas to every year of the scenario
    from outbreak_size.interventions import comparator_name

    year = build_projection_rows(rows, out, comparator_name(3))
    assert year["estimated_mmr_cov"].to_list() == [3.0, 2.0, 3.0, 4.0]
    assert year["nonmed_exempt_pct"].to_list() == [0.5, 2.0, 3.0, 4.0]


def test_the_state_risk_order_is_by_the_papers_rank_or_by_the_cases_per_resident():
    from outbreak_size.interventions import state_risk_order

    state_risk = pl.DataFrame(
        {
            "state": ["A", "B", "C"],
            "unconditioned_risk_rank": [3.0, 2.0, 1.0],
            "mean_unconditioned_projection": [100.0, 90.0, 80.0],
        }
    )
    population = {"A": 1000.0, "B": 100.0, "C": 400.0}
    assert state_risk_order(state_risk, population) == ["A", "B", "C"]
    # per resident: A 0.1, B 0.9, C 0.2
    assert state_risk_order(state_risk, population, per_person=True) == [
        "B",
        "C",
        "A",
    ]
    # a state outside the population table is not listed
    assert state_risk_order(state_risk, {"A": 1.0}) == ["A"]


def test_the_uniform_comparator_of_the_same_number_of_counties_has_its_own_name():
    from outbreak_size.interventions import comparator_name, has_uniform

    assert comparator_name(5, places=10) == "link_uniform_pp_5pp_c10_resume"
    assert comparator_name(3, places=10) != comparator_name(3)
    # the comparator of a share of the residents has the share in its name
    assert comparator_name(5, residents=10) == "link_uniform_pp_5pp_r10_resume"
    assert (
        len(
            {
                comparator_name(5),
                comparator_name(5, places=10),
                comparator_name(5, residents=10),
            }
        )
        == 3
    )
    with pytest.raises(ValueError, match="not both"):
        comparator_name(5, places=10, residents=10)
    # the groups that have a uniform comparator: the shares of the residents (5%, 10% and 20%), the
    # benchmark of 8 cases, and the main same-number-of-counties group (10%), not the 5% and 20% of the counties
    assert has_uniform("n8") and has_uniform("places_314_10")
    assert (
        has_uniform("pop5") and has_uniform("pop10") and has_uniform("pop20")
    )
    assert not has_uniform("pop30")
    assert not has_uniform("places_157_5") and not has_uniform("places_627_20")


def test_a_state_strategy_fills_the_state_that_crosses_the_target_with_its_counties():
    from outbreak_size.interventions import select_strategies

    fips = ["1", "2", "3", "4", "5", "6"]
    states = ["A", "A", "B", "B", "B", "C"]
    residents = [30.0, 20.0, 40.0, 30.0, 20.0, 60.0]
    # A (50) fits under 100; B (90) would cross it: B's counties in the order of the
    # county list ["3", "4", "5"] are added until the total is closest to 100: 50 + 40
    # = 90 (|10|), 50 + 70 = 120 (|20|) -> only county 3
    shares = select_strategies(
        {},
        {"s": ["A", "B", "C"]},
        fips,
        states,
        residents,
        100.0,
        {"s": ["6", "3", "4", "5", "1", "2"]},
    )
    assert shares["s"].tolist() == [1, 1, 1, 0, 0, 0]
    # a target of 160 that A and B (140) fit under: both whole; C's county would
    # land 40 over (200), against 20 under without it, so it is not added
    shares = select_strategies(
        {},
        {"s": ["A", "B", "C"]},
        fips,
        states,
        residents,
        160.0,
        {"s": ["6"]},
    )
    assert shares["s"].tolist() == [1, 1, 1, 1, 1, 0]
    # a state of a strategy without a county list stays whole (the closest prefix)
    shares = select_strategies(
        {}, {"s": ["A", "B", "C"]}, fips, states, residents, 100.0
    )
    assert shares["s"].tolist() == [
        1,
        1,
        1,
        1,
        1,
        0,
    ]  # 140 is 40 over; 50 is 50 under
    # nothing of the crossing state when the target is nearly met: closer to stop
    shares = select_strategies(
        {},
        {"s": ["A", "B", "C"]},
        fips,
        states,
        residents,
        52.0,
        {"s": ["3", "4", "5"]},
    )
    assert shares["s"].tolist() == [1, 1, 0, 0, 0, 0]


def test_the_names_of_the_designs_say_what_the_exemptions_do():
    from outbreak_size.interventions import (
        MAIN_EXEMPTIONS,
        campaign_name,
        comparator_name,
    )

    assert MAIN_EXEMPTIONS == "link"
    assert (
        campaign_name(5) == "link_improve_all_5pp_resume"
    )  # the main design is the default
    assert campaign_name(5, "link") == "link_improve_all_5pp_resume"
    assert campaign_name(5, "prop") == "nme_improve_all_5pp_resume"
    assert (
        comparator_name(3, exemptions="link") == "link_uniform_pp_3pp_resume"
    )
    assert (
        comparator_name(10, exemptions="link", places=10)
        == "link_uniform_pp_10pp_c10_resume"
    )
    with pytest.raises(KeyError):
        campaign_name(5, "other")
    with pytest.raises(
        KeyError
    ):  # there is no design that leaves the exemptions as they are
        campaign_name(5, None)


def test_a_coverage_gain_lowers_the_exemptions_at_the_rate_of_a_ban():
    from outbreak_size.interventions import linked_nme_delta

    # a ban removes a point of NME and raises the coverage by `slope` points: a gain of 3
    # points at slope 0.75 comes with 4 points fewer exemptions, at most to 0
    out = linked_nme_delta([10.0, 2.0, 0.0, 6.0], [3.0, 3.0, 3.0, 0.0], 0.75)
    assert out.tolist() == pytest.approx([-4.0, -2.0, 0.0, 0.0])
    # no gain, no change; a negative gain (a county that cannot gain) changes nothing
    assert linked_nme_delta([5.0], [-1.0], 0.75).tolist() == [0.0]


def test_the_runs_of_the_figure_are_the_bases_of_script_11_without_the_placebo():
    from outbreak_size.interventions import (
        BASELINE_ONLY_BASES,
        MAIN_BASES,
        POLICY_SCENARIOS,
        runs_of_the_figure,
    )

    main = runs_of_the_figure(main_only=True)
    assert main == [(b, "baseline") for b in ["no_intervention", *MAIN_BASES]]
    allruns = runs_of_the_figure()
    assert ("placebo_zero", "baseline") not in allruns
    assert all(s == "baseline" for b, s in allruns if b in BASELINE_ONLY_BASES)
    # the main and no-intervention runs of every scenario, the others in the baseline only
    assert len(allruns) == (1 + len(MAIN_BASES)) * len(POLICY_SCENARIOS) + len(
        BASELINE_ONLY_BASES
    )
