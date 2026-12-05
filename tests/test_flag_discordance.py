"""Flags, groups and covariate percentiles of the discordance figure
(outbreak_size.flag_discordance)."""

import numpy as np
import polars as pl
import pytest

from outbreak_size.flag_discordance import (
    BASELINE_SCORES,
    COVARIATES,
    GROUPS,
    MECHANISTIC_FLAG,
    MECHANISTIC_SCORE,
    POPULATION_SCORE,
    PRIOR_CASES_SCORE,
    STATISTICAL_FLAG,
    STATISTICAL_SCORE,
    add_flags,
    add_groups,
    add_percentiles,
    cases_found,
    concentration_places,
    covariate_gaps,
    different_covariates,
    discordance_places,
    discordance_rates,
    group_counts,
    group_medians,
    group_percentiles,
    mean_cases_found,
    top_share_flags,
)


def test_the_highest_share_of_the_scores_is_flagged():
    score = [5, 1, 4, 2, 3, 9, 8, 7, 6, 0]
    # a share of 0.2 of 10 places: the 2 highest (9 and 8)
    assert top_share_flags(score, 0.2).tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
    ]


def test_a_tie_across_the_cutoff_is_left_out():
    # 10 places, 2 flagged: the two 9s are the two highest and tie with each other
    score = [9, 9, 3, 2, 1, 1, 0, 0, 0, 0]
    assert top_share_flags(score, 0.2).tolist()[:3] == [True, True, False]
    # the second and third highest tie across the cutoff: both are left out, 1 place
    flags = top_share_flags([9, 8, 8, 2, 1, 1, 0, 0, 0, 0], 0.2)
    assert flags.tolist() == [True] + [False] * 9
    # three places tie for the last flags (as the three places of 2026 at the cutoff of 29)
    assert top_share_flags([5, 4, 3, 3, 3, 0, 0, 0, 0, 0], 0.3).sum() == 2
    with pytest.raises(ValueError, match="no score"):
        top_share_flags([1.0, np.nan] + [0.0] * 8, 0.2)


def places():
    """Two years of 5 places, a flag share of 0.2 (one place per year per model)."""
    return pl.DataFrame(
        {
            "year": [2024] * 5 + [2025] * 5,
            "cases": [50, 12, 0, 3, 11, 30, 0, 10, 2, 1],
            STATISTICAL_SCORE: [9.0, 8, 1, 2, 3, 1, 2, 3, 9, 4],
            MECHANISTIC_SCORE: [1.0, 2, 3, 4, 9, 9, 8, 1, 2, 3],
            "fraction_white": [
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.5,
                0.5,
                0.6,
                0.7,
                None,
            ],
        }
    )


def test_each_year_flags_its_own_highest_share():
    flagged = add_flags(places(), 0.2)
    # statistical: place 1 of 2024 (score 9) and place 4 of 2025 (score 9)
    assert flagged.filter(pl.col("year") == 2024)[
        STATISTICAL_FLAG
    ].to_list() == [True, False, False, False, False]
    assert flagged.filter(pl.col("year") == 2025)[
        STATISTICAL_FLAG
    ].to_list() == [False, False, False, True, False]
    # mechanistic: place 5 of 2024 and place 1 of 2025
    assert flagged.filter(pl.col("year") == 2024)[
        MECHANISTIC_FLAG
    ].to_list() == [False, False, False, False, True]
    assert flagged.filter(pl.col("year") == 2025)[
        MECHANISTIC_FLAG
    ].to_list() == [True, False, False, False, False]


def test_places_with_enough_cases_are_grouped_by_who_flagged_them():
    grouped = add_groups(add_flags(places(), 0.2), 10)
    # 10+ cases: 2024 places 1, 2, 5 and 2025 places 1, 3
    assert grouped.height == 5
    assert grouped["cases"].to_list() == [50, 12, 11, 30, 10]
    assert grouped["group"].to_list() == [
        "Statistical only",  # 2024 place 1: statistical only
        "Neither",  # 2024 place 2
        "Mechanistic only",  # 2024 place 5: mechanistic only
        "Mechanistic only",  # 2025 place 1: mechanistic only
        "Neither",  # 2025 place 3
    ]


def test_counts_per_year_and_pooled_with_the_share_the_models_disagree_on():
    grouped = add_groups(add_flags(places(), 0.2), 10)
    counts = group_counts(grouped)
    assert set(counts["Group"]) == set(GROUPS)
    # every year has a row for every group, zeros included
    assert counts.height == len(GROUPS) * 3  # 2024, 2025, All years

    def get(year, group):
        return counts.filter(
            (pl.col("Year") == year) & (pl.col("Group") == group)
        )

    assert get("2024", "Statistical only")["Places"].item() == 1
    assert get("2024", "Both")["Places"].item() == 0
    # 2024: 3 places, 2 flagged by one model only; 2025: 2 places, 1; all years 3 of 5
    assert get("2024", "Neither")[
        "Share flagged by one model only"
    ].item() == pytest.approx(2 / 3)
    assert get("2025", "Both")[
        "Share flagged by one model only"
    ].item() == pytest.approx(1 / 2)
    assert get("All years", "Both")[
        "Share flagged by one model only"
    ].item() == pytest.approx(3 / 5)
    assert get("All years", "Mechanistic only")["Places"].item() == 2


def test_percentiles_are_the_scale_of_figure_4a_among_the_places_of_the_same_year_with_ties_averaged():
    out = add_percentiles(places(), ["fraction_white"])[
        "fraction_white percentile"
    ].to_list()
    # 2024: values 0.1 .. 0.5 -> ranks 1..5 -> (rank - 1) / 4 of 100: 0, 25, 50, 75, 100
    assert out[:5] == pytest.approx([0, 25, 50, 75, 100])
    # 2025: 0.5, 0.5, 0.6, 0.7 and a missing value: ranks 1.5, 1.5, 3, 4 of the 4 with
    # values -> (rank - 1) / 3 of 100
    assert out[5:9] == pytest.approx([100 / 6, 100 / 6, 200 / 3, 100])
    assert out[9] is None
    # the same numbers as the percentile of Figure 4a (outbreak_size.ranking)
    from outbreak_size.ranking import percentile_of_scores

    assert out[5:9] == pytest.approx(
        percentile_of_scores([0.5, 0.5, 0.6, 0.7])
    )


def test_group_percentiles_give_the_quartiles_of_the_places_with_a_value():
    grouped = pl.DataFrame(
        {
            "group": ["Both"] * 5 + ["Neither"],
            "x percentile": [10.0, 20, 30, 40, 50, None],
        }
    )
    out = group_percentiles(grouped, ["x"], ["Both", "Neither"])
    both = out.filter(pl.col("Group") == "Both").row(0, named=True)
    assert (both["Places"], both["Q1"], both["Median"], both["Q3"]) == (
        5,
        20,
        30,
        40,
    )
    none = out.filter(pl.col("Group") == "Neither").row(0, named=True)
    assert none["Places"] == 0 and np.isnan(none["Median"])


def test_a_covariate_is_different_when_the_medians_of_the_two_groups_are_far_apart():
    summary = pl.DataFrame(
        {
            "Covariate": ["a", "a", "b", "b", "c", "c"],
            "Group": ["Statistical only", "Mechanistic only"] * 3,
            "Places": [5, 5, 5, 5, 5, 0],
            "Q1": [0.0] * 6,
            "Median": [70.0, 55.0, 50.0, 60.0, 30.0, float("nan")],
            "Q3": [0.0] * 6,
        }
    )
    # a: gap 15; b: gap exactly 10 (enough); c: a group without places (no median)
    assert different_covariates(summary, 10) == ["a", "b"]
    assert different_covariates(summary, 12) == ["a"]


def test_the_outcome_column_of_the_groups_can_be_the_outbreak_cases():
    flagged = add_flags(places(), 0.2).with_columns(
        cases_outbreak=pl.Series([40, 0, 0, 0, 12, 0, 0, 11, 0, 0])
    )
    # outbreak cases of 10+: 2024 places 1 and 5, 2025 place 3 (cases 0 and 12 and 10 elsewhere)
    grouped = add_groups(flagged, 10, "cases_outbreak")
    assert grouped["cases_outbreak"].to_list() == [40, 12, 11]
    assert grouped["group"].to_list() == [
        "Statistical only",
        "Mechanistic only",
        "Neither",
    ]


def test_discordance_rates_have_the_models_own_flags_as_denominators():
    # 2024: Both 1, Statistical only 3, Mechanistic only 0
    # 2025: Both 0, Statistical only 0, Mechanistic only 2
    grouped = pl.DataFrame(
        {
            "year": [2024] * 4 + [2025] * 2,
            "group": ["Both"]
            + ["Statistical only"] * 3
            + ["Mechanistic only"] * 2,
        }
    )
    rates = discordance_rates(group_counts(grouped))

    def get(year):
        return rates.filter(pl.col("Year") == year).row(0, named=True)

    # 4 flagged by the statistical model, 3 of them not by the mechanistic
    assert get("2024")["Flagged by statistical"] == 4
    assert get("2024")["Of them not flagged by mechanistic"] == pytest.approx(
        3 / 4
    )
    # 1 flagged by the mechanistic model, shared with the statistical model
    assert get("2024")["Of them not flagged by statistical"] == 0
    assert get("2024")["Of them flagged by one only"] == pytest.approx(3 / 4)
    # no place flagged by the statistical model in 2025: no share
    assert np.isnan(get("2025")["Of them not flagged by mechanistic"])
    assert get("2025")["Of them not flagged by statistical"] == 1
    # all years: 6 places, 5 flagged by one model only
    assert get("All years")["Flagged by either"] == 6
    assert get("All years")["Of them flagged by one only"] == pytest.approx(
        5 / 6
    )


def test_covariate_gaps_use_strictly_more_than_the_minimum_and_both_units():
    grouped = pl.DataFrame(
        {
            "group": ["Statistical only"] * 3 + ["Mechanistic only"] * 3,
            "x": [0.5, 0.7, 0.9, 0.1, 0.2, 0.3],
            "x percentile": [70.0, 80, 90, 55, 60, 65],
            "y": [1.0, 2, 3, 1, 2, 3],
            # a gap of exactly 10 points: not more than 10
            "y percentile": [70.0, 70, 70, 60, 60, 60],
        }
    )
    groups = ["Statistical only", "Mechanistic only"]
    gaps = covariate_gaps(
        group_percentiles(grouped, ["x", "y"], groups),
        group_medians(grouped, ["x", "y"], groups),
        10,
    )
    x, y = (
        gaps.filter(pl.col("Covariate") == c).row(0, named=True) for c in "xy"
    )
    assert x["Percentile gap"] == pytest.approx(20.0)  # medians 80 and 60
    assert x["Gap in own units"] == pytest.approx(0.5)  # medians 0.7 and 0.2
    assert x["Gap over 10 points"] is True
    assert y["Percentile gap"] == pytest.approx(10.0)
    assert y["Gap over 10 points"] is False


def discordance_input():
    """2022: 11 places, ten with cases (a flag share of 0.2 flags two per model) and
    one without (its covariates still count in the percentiles); 2021: two places
    with many cases that the first year leaves out."""
    n = 11
    stat = [9.0, 8, 1, 2, 3, 4, 5, 6, 7, 0.5, 0.1]
    mech = [1.0, 2, 3, 4, 9, 8, 5, 6, 7, 0.5, 0.1]
    cases = [50, 12, 8, 3, 11, 30, 6, 10, 2, 1, 0]
    # the baselines: the population rises with the place; the prior cases are 5
    # in place 0 and none in the others, but 7 in place 10, the place with no
    # case this year (it is not among the places the percentiles rank)
    population = [100.0 * (i + 1) for i in range(n)]
    prior = [5.0] + [0.0] * 9 + [7.0]
    rows = pl.DataFrame(
        {
            "year": [2022] * n,
            "fips": [f"{i:05d}" for i in range(n)],
            "state": ["S"] * n,
            "county": [f"C{i}" for i in range(n)],
            "cases": cases,
            "cases_outbreak": cases,
            STATISTICAL_SCORE: stat,
            MECHANISTIC_SCORE: mech,
            POPULATION_SCORE: population,
            PRIOR_CASES_SCORE: prior,
            **{c: [float(i) for i in range(n)] for c in COVARIATES},
        }
    )
    older = rows.head(2).with_columns(
        year=pl.lit(2021, dtype=pl.Int64),
        cases=pl.lit(99, dtype=pl.Int64),
        cases_outbreak=pl.lit(99, dtype=pl.Int64),
    )
    return pl.concat([older, rows])


def test_the_places_with_enough_cases_are_kept_and_the_unflagged_ones_are_neither():
    kept = discordance_places(
        discordance_input(),
        2022,
        share=0.2,
        level=10,
        outcome="cases_outbreak",
    )
    # the places with 10+ outbreak cases: 0, 1 (flagged by the statistical
    # model), 4, 5 (the mechanistic model) and 7 (neither: kept, in the group
    # Neither, for the denominators of the cases found); most cases first
    assert kept["fips"].to_list() == [
        "00000",
        "00005",
        "00001",
        "00004",
        "00007",
    ]
    assert kept["group"].to_list() == [
        "Statistical only",
        "Mechanistic only",
        "Statistical only",
        "Mechanistic only",
        "Neither",
    ]
    assert set(kept["year"]) == {2022}


def test_the_file_holds_percentiles_and_covariates_and_no_model_score():
    kept = discordance_places(
        discordance_input(),
        2022,
        share=0.2,
        level=10,
        outcome="cases_outbreak",
    )
    assert STATISTICAL_SCORE not in kept.columns
    assert MECHANISTIC_SCORE not in kept.columns
    assert not set(BASELINE_SCORES) & set(kept.columns)
    assert kept.columns[:10] == [
        "year",
        "fips",
        "state",
        "county",
        "cases_outbreak",
        "group",
        f"{STATISTICAL_SCORE} percentile",
        f"{MECHANISTIC_SCORE} percentile",
        f"{POPULATION_SCORE} percentile",
        f"{PRIOR_CASES_SCORE} percentile",
    ]
    first = kept.row(0, named=True)  # place 0
    # every percentile is among all 11 places of the year, (rank - 1) / 10 of 100: the
    # highest statistical score (9.0), the mechanistic score 1.0 (rank 3 of 11), the
    # smallest population (rank 1), the prior cases of 5 (rank 10: the nine places
    # with none tie below it and place 10, with 7, is above)
    assert first[f"{STATISTICAL_SCORE} percentile"] == pytest.approx(100.0)
    assert first[f"{MECHANISTIC_SCORE} percentile"] == pytest.approx(
        100 * 2 / 10
    )
    assert first[f"{POPULATION_SCORE} percentile"] == pytest.approx(0.0)
    assert first[f"{PRIOR_CASES_SCORE} percentile"] == pytest.approx(
        100 * 9 / 10
    )
    assert first["estimated_mmr_cov"] == 0.0
    assert first["estimated_mmr_cov percentile"] == pytest.approx(0.0)


# --- the cases found -------------------------------------------------------------

PERCENTILE = f"{STATISTICAL_SCORE} percentile"


def one_year(cases, percentiles, year=2022):
    return pl.DataFrame(
        {
            "year": [year] * len(cases),
            "cases_outbreak": cases,
            PERCENTILE: percentiles,
        }
    )


def test_the_cases_found_are_the_share_of_the_cases_in_the_highest_places():
    # cases 100, 50, 30, 20, 10 (210 in all) at the percentiles 100, 80, 60, 40, 20
    places = one_year([100, 50, 30, 20, 10], [100, 80, 60, 40, 20])
    found = cases_found(places, PERCENTILE, [0.0, 0.2, 0.4, 0.6])
    # a place is in the highest x% when its percentile is above 100 - 100 x:
    # none for 0%, the first for 20% (80 is not above 80), two for 40%, three for 60%
    assert found == pytest.approx(
        [0.0, 100 / 210 * 100, 150 / 210 * 100, 180 / 210 * 100]
    )


def test_the_cases_found_leave_out_a_tie_at_the_cutoff():
    # cases 6, 0, 3 at the percentiles 50, 50, 100: the top 34% are 2 places, the
    # tie group does not fit in them and is left out: 3 of the 9 cases
    places = one_year([6, 0, 3], [50, 50, 100])
    found = cases_found(places, PERCENTILE, [0.34])
    assert found == pytest.approx([100 * 3 / 9])


def test_the_cases_found_at_the_flag_share_are_the_cases_of_the_flagged_places():
    # 30 places with a case, a multiple of 10: the place at the 90th percentile
    # exactly (the 4th highest) is not flagged (the top 3 are), nor in the top 10%
    n = 30
    rng = np.random.default_rng(0)
    cases = rng.integers(1, 100, n)
    year = pl.DataFrame(
        {
            "year": [2022] * n,
            "fips": [f"{i:05d}" for i in range(n)],
            "state": ["S"] * n,
            "county": [f"C{i}" for i in range(n)],
            "cases": cases,
            "cases_outbreak": cases,
            STATISTICAL_SCORE: rng.permutation(n).astype(float),
            MECHANISTIC_SCORE: rng.permutation(n).astype(float),
            POPULATION_SCORE: rng.permutation(n).astype(float),
            PRIOR_CASES_SCORE: rng.permutation(n).astype(float),
            **{c: rng.normal(size=n) for c in COVARIATES},
        }
    )
    grouped = discordance_places(
        year, 2022, share=0.1, level=1, outcome="cases_outbreak"
    )
    flagged = grouped.filter(
        pl.col("group").is_in(["Both", "Statistical only"])
    )
    assert flagged.height == 3
    for column, flag_groups in (
        (PERCENTILE, ["Both", "Statistical only"]),
        (f"{MECHANISTIC_SCORE} percentile", ["Both", "Mechanistic only"]),
    ):
        in_flags = grouped.filter(pl.col("group").is_in(flag_groups))
        expected = 100 * in_flags["cases_outbreak"].sum() / cases.sum()
        assert cases_found(grouped, column, [0.1])[0] == pytest.approx(
            expected
        )


def test_the_mean_of_the_cases_found_gives_every_year_with_places_the_same_weight():
    a = one_year([100, 50, 30, 20, 10], [100, 80, 60, 40, 20], year=2022)
    b = one_year(
        [10, 10], [100, 50], year=2024
    )  # the highest holds half of the cases
    grouped = pl.concat([a, b])
    mean, places = mean_cases_found(grouped, PERCENTILE, [0.2, 0.6])
    # the mean of the curves of the two years, each of the same weight
    first = cases_found(a, PERCENTILE, [0.2, 0.6])
    second = cases_found(b, PERCENTILE, [0.2, 0.6])
    assert mean == pytest.approx((first + second) / 2)
    assert places == {2022: 5, 2024: 2}  # a year without a place is not there


def test_the_concentration_places_are_those_with_a_case_ranked_among_themselves():
    places = concentration_places(discordance_input(), 2022)
    # place 10 has no case in 2022 and the places of 2021 are left out
    assert places.height == 10
    assert set(places["year"]) == {2022}
    population = f"{POPULATION_SCORE} percentile"
    prior = f"{PRIOR_CASES_SCORE} percentile"
    assert places.columns == [
        "year",
        "fips",
        "cases_outbreak",
        f"{STATISTICAL_SCORE} percentile",
        f"{MECHANISTIC_SCORE} percentile",
        population,
        prior,
    ]
    # population ranks the 10 places with a case 10, 20, ..., 100 (place i has the
    # rank i + 1, percentile (rank - 1) / 9 of 100); the prior cases: the 9 places with
    # none tie at the average rank 5 (percentile 100 * 4 / 9) and place 0, with 5, is
    # the highest
    by_place = {row["fips"]: row for row in places.iter_rows(named=True)}
    assert by_place["00005"][population] == pytest.approx(100 * 5 / 9)
    assert by_place["00000"][prior] == pytest.approx(100.0)
    assert by_place["00007"][prior] == pytest.approx(100 * 4 / 9)
    assert by_place["00000"][
        f"{STATISTICAL_SCORE} percentile"
    ] == pytest.approx(100.0)
    assert by_place["00000"][
        f"{MECHANISTIC_SCORE} percentile"
    ] == pytest.approx(100 * 1 / 9)
    # the share of ALL the 133 outbreak cases of the places with a case that are
    # in the highest 20% / 50% by population: places 8, 9 (3 cases) and 5 to 9
    # (30 + 6 + 10 + 2 + 1 = 49 cases)
    found = cases_found(places, population, [0.2, 0.5])
    assert found == pytest.approx([100 * 3 / 133, 100 * 49 / 133])


def test_the_risk_classes_are_counts_of_places_and_the_top_class_is_the_flagged_set():
    from outbreak_size.flag_discordance import risk_classes
    from outbreak_size.ranking import top_share_count

    n = 3137
    score = np.random.default_rng(0).normal(size=n)
    classes = risk_classes(score)
    sizes = np.bincount(classes, minlength=5)  # the lowest 20% first
    edges = [top_share_count(share, n) for share in (0.2, 0.4, 0.6, 0.8)]
    # the highest 20% are ceil(0.2 n) places, the next class the places up to ceil(0.4 n)...
    assert sizes.tolist() == [
        n - edges[3],
        edges[3] - edges[2],
        edges[2] - edges[1],
        edges[1] - edges[0],
        edges[0],
    ]
    assert sizes.tolist() == [627, 627, 628, 627, 628]
    assert (classes == 4).tolist() == top_share_flags(score, 0.2).tolist()
    # a higher score is never in a lower class
    order = np.argsort(score)
    assert (np.diff(classes[order]) >= 0).all()


def test_a_tie_across_a_class_boundary_falls_in_the_lower_class():
    from outbreak_size.flag_discordance import risk_classes

    # ten places: the highest 20% are 2, but the second and third tie (8, 8): both left out
    # of the top class, as the flags leave them out; the top 40% (4 places) hold them
    score = [9.0, 8.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    assert risk_classes(score).tolist() == [4, 3, 3, 3, 2, 2, 1, 1, 0, 0]


def test_a_place_with_only_imported_cases_is_one_of_the_concentration_places():
    # place 8 had 2 cases in 2022, all imported: it had a case (an introduction) but no outbreak
    # case, and it is ranked with the others (with 0 outbreak cases), as the places of the
    # outbreak condition of the scoring tables are those with a case of any kind
    places = discordance_input().with_columns(
        cases_outbreak=pl.when(
            (pl.col("year") == 2022) & (pl.col("fips") == "00008")
        )
        .then(pl.lit(0, dtype=pl.Int64))
        .otherwise(pl.col("cases_outbreak"))
    )
    kept = concentration_places(places, 2022)
    assert kept.height == 10
    assert "00008" in kept["fips"].to_list()
