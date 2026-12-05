"""The event-matched scores (outbreak_size.event_scores) and the scoring of a
model that has a score of its own for some levels (county_scores.LevelScores)."""

import numpy as np
import polars as pl
import pytest
from scipy.stats import poisson

from outbreak_size.county_scores import (
    CONDITIONS,
    LevelScores,
    ScoreBook,
    outcome_scores,
    point_spearman,
    score_places,
)
from outbreak_size.event_scores import (
    EVENT_LEVELS,
    import_count_moments,
    mechanistic_event_scores,
    multichain_event_scores,
    probability_of_level,
    ranked_by,
    statistical_event_scores,
    statistical_outbreak_event_score,
)
from outbreak_size.future_seeding import world_cases
from outbreak_size.place_scores import (
    level_score_column,
    place_score_table,
    place_value_table,
    score_column,
)
from outbreak_size.summary_scores import (
    YearPlaces,
    check_means,
    single_year_summary,
    window_column,
)


def test_the_levels_with_a_score_of_their_own_are_those_above_one_case():
    assert EVENT_LEVELS == (5, 10, 20)


def test_places_are_ranked_by_the_score_and_ties_by_the_base():
    # scores 1, 1, 2 with the base 0, 1, 0: the third place is the highest, the
    # first two are ordered by the base
    assert ranked_by([1, 1, 2], [0, 1, 0]).tolist() == [1, 2, 3]
    # tied in both: the same rank
    assert ranked_by([1, 1, 0], [5, 5, 9]).tolist() == [2, 2, 1]


def test_the_probability_of_a_level_counts_two_imports_and_a_smaller_outbreak():
    one = np.array([1.0])
    # a seeded place (p = 1) with 2 expected imports and an outbreak of 3: the
    # cases reach 5 with at least 2 imports: P(n >= 2) = 1 - 3 exp(-2)
    p = probability_of_level(np.array([3]), one, np.array([2.0]), 5)
    assert p[0] == pytest.approx(1 - 3 * np.exp(-2))
    # an outbreak of 4 needs one import: P(n >= 1)
    assert probability_of_level(np.array([4]), one, np.array([2.0]), 5)[
        0
    ] == pytest.approx(1 - np.exp(-2))
    # an outbreak of 5 or more reaches the level without an import
    assert (
        probability_of_level(np.array([40]), one, np.array([2.0]), 5)[0] == 1.0
    )
    # a place that is not seeded (p = 0) has the imports alone: 5 imports
    assert probability_of_level(np.array([40]), 0 * one, np.array([2.0]), 5)[
        0
    ] == pytest.approx(poisson.sf(4, 2.0))
    # a place seeded with probability 0.3: the mixture of the two
    mixed = probability_of_level(
        np.array([3]), np.array([0.3]), np.array([2.0]), 5
    )
    assert mixed[0] == pytest.approx(
        0.3 * (1 - 3 * np.exp(-2)) + 0.7 * poisson.sf(4, 2.0)
    )
    # no expected imports: the outbreak alone, if the place is seeded
    assert (
        probability_of_level(np.array([30]), one, np.array([0.0]), 5)[0] == 1.0
    )
    assert (
        probability_of_level(np.array([30]), 0.4 * one, np.array([0.0]), 5)[0]
        == 0.4
    )
    assert (
        probability_of_level(np.array([30]), 0 * one, np.array([0.0]), 5)[0]
        == 0.0
    )


def test_the_probability_of_a_level_is_that_of_the_simulated_cases():
    # the cases of the model are world_cases(size, seeded, Poisson imports),
    # a place seeded with its probability: the share of the simulated draws
    # that reach the level is the mean probability
    rng = np.random.default_rng(1)
    lam = np.full((200_000, 3), [0.3, 1.5, 4.0])
    probability = np.full(lam.shape, [0.2, 0.7, 0.95])
    size = rng.integers(0, 8, size=lam.shape)
    seeded = rng.random(lam.shape) < probability
    imports = rng.poisson(lam)
    cases = world_cases(size, seeded, imports)[1]
    for level in (5, 10, 20):
        simulated = (cases >= level).mean(axis=0)
        exact = probability_of_level(size, probability, lam, level).mean(
            axis=0
        )
        standard_error = np.sqrt(simulated * (1 - simulated) / lam.shape[0])
        assert (
            np.abs(simulated - exact).max() < 4 * standard_error.max() + 1e-9
        )


def test_the_statistical_score_is_the_probability_of_the_level():
    # three places, four draws; 2 expected imports in every draw of the first
    # and third places, 0.01 in the second
    size = np.array([[10, 2, 0], [10, 2, 0], [0, 2, 5], [0, 2, 5]])
    imports = np.tile([2.0, 0.01, 0.5], (4, 1))
    probability = 1 - np.exp(-imports)  # the importation model's probability
    expected = np.array([3.0, 1.0, 2.0])
    expected_outbreak = np.array([4.0, 2.0, 3.0])
    cases, outbreak = statistical_event_scores(
        size, probability, imports, expected, expected_outbreak, levels=(5,)
    )
    # P(cases >= 5) by hand, a draw at a time: size 10 or 5 in a seeded place
    # reaches 5 alone (p), else the imports must (5 imports); size 0: 5 imports;
    # size 2 in a seeded place: 3 imports
    p1, p2, p3 = (1 - np.exp(-2.0)), (1 - np.exp(-0.01)), (1 - np.exp(-0.5))
    first = (
        2 * (p1 + (1 - p1) * poisson.sf(4, 2.0)) + 2 * poisson.sf(4, 2.0)
    ) / 4
    second = p2 * poisson.sf(2, 0.01) + (1 - p2) * poisson.sf(4, 0.01)
    third = (
        2 * poisson.sf(4, 0.5) + 2 * (p3 + (1 - p3) * poisson.sf(4, 0.5))
    ) / 4
    assert first > third > second
    assert cases.at(5).tolist() == [3, 1, 2]
    # outbreak cases, 5+: 2 of 4 draws for the first and third, none for the
    # second; the tie is broken by the expected outbreak
    assert outbreak.at(5).tolist() == [3, 1, 2]
    # a level without a score of its own keeps the expected cases
    assert cases.at(1).tolist() == expected.tolist()
    assert outbreak.default.tolist() == expected_outbreak.tolist()
    assert cases.at(10).tolist() == expected.tolist()  # not asked for here


def test_two_places_that_differ_only_in_the_chance_of_many_imports_are_ordered_by_it():
    # the same outbreak size (3) in every draw; the first place expects 3
    # imports, the second 0.3: at 5+ cases the first can reach 5 with 2 imports
    # (P(n >= 2) = 0.8), the second hardly ever
    size = np.full((50, 2), 3)
    imports = np.tile([3.0, 0.3], (50, 1))
    cases, _ = statistical_event_scores(
        size,
        1 - np.exp(-imports),
        imports,
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0]),
        levels=(5,),
    )
    assert cases.at(5).tolist() == [
        2,
        1,
    ]  # the first is the higher risk although its expected cases are lower


def test_the_probability_of_a_level_ranks_a_place_that_could_have_a_big_outbreak_above_a_sure_small_one():
    # the first place always has 4 cases, the second has 20 in a draw in ten
    size = np.array([[4] * 10, [0] * 9 + [20]]).T
    imports = np.ones(size.shape)
    expected = size.mean(
        axis=0
    )  # 4 and 2: the expected cases favour the first
    cases, _ = statistical_event_scores(
        size, 1 - np.exp(-imports), imports, expected, expected, levels=(10,)
    )
    assert expected[0] > expected[1]
    assert cases.at(10)[1] > cases.at(10)[0]


def test_the_mechanistic_score_is_the_probability_of_the_level_of_its_poisson_outbreak():
    rng = np.random.default_rng(4)
    lam = rng.gamma(
        0.5, 1.0, size=(300, 3)
    )  # three places, 300 draws of the expected imports
    mean = np.array([0.5, 3.0, 10.0])
    expected = np.array([1.0, 2.0, 3.0])
    probability = 1 - np.exp(-lam)
    moments = import_count_moments(probability, lam, levels=(5,))
    scores = mechanistic_event_scores(mean, moments, expected, levels=(5,))
    # the same probability by summing the imports one at a time (scipy's pmf
    # and tails): mean over the draws of p P(n + size >= 5) + (1 - p) P(n >= 5)
    brute = np.zeros(3)
    for d in range(lam.shape[0]):
        for place in range(3):
            seeded, other = 0.0, 0.0
            for n in range(0, 80):
                pmf = poisson.pmf(n, lam[d, place])
                seeded += pmf * (
                    poisson.sf(5 - n - 1, mean[place]) if n < 5 else 1.0
                )
                other += pmf * (n >= 5)
            p = probability[d, place]
            brute[place] += (p * seeded + (1 - p) * other) / lam.shape[0]
    assert scores.at(5).tolist() == ranked_by(brute, expected).tolist()


def test_the_mechanistic_probability_is_that_of_the_simulated_cases():
    rng = np.random.default_rng(6)
    lam = np.tile(np.array([0.2, 1.0, 3.0]), (200_000, 1))
    probability = np.tile(np.array([0.1, 0.5, 0.9]), (200_000, 1))
    mu = np.array([1.0, 2.0, 0.5])
    size = rng.poisson(mu, size=lam.shape)
    seeded = rng.random(lam.shape) < probability
    imports = rng.poisson(lam)
    moments = import_count_moments(probability, lam, levels=(5, 10))
    for level in (5, 10):
        simulated = (world_cases(size, seeded, imports)[1] >= level).mean(
            axis=0
        )
        exact = moments["tail"][level] + sum(
            moments["pmf"][n] * poisson.sf(level - n - 1, mu)
            for n in range(level)
        )
        standard_error = np.sqrt(simulated * (1 - simulated) / lam.shape[0])
        assert (
            np.abs(simulated - exact).max() < 4 * standard_error.max() + 1e-9
        )


def toy_places():
    """40 places with 0 to 25 cases and two scores that disagree about the
    places of 5+ cases."""
    rng = np.random.default_rng(3)
    truth = np.zeros(40, dtype=int)
    truth[[2, 7, 11, 19, 23, 30, 36]] = [1, 6, 12, 25, 5, 3, 9]
    default = truth + rng.normal(size=40) * 2
    own = truth + rng.normal(size=40) * 0.5
    return truth, default, own


def test_a_score_of_its_own_ranks_the_places_at_its_level_only():
    truth, default, own = toy_places()
    score = LevelScores(default, {5: own})
    row = score_places(
        "M", 2021, CONDITIONS[0], truth, score, None, None, None
    )
    plain = score_places(
        "M", 2021, CONDITIONS[0], truth, default, None, None, None
    )
    assert row["AUROC, 5+ (%)"] == outcome_scores(own, truth, 5)[0]
    assert row["Average precision, 5+ (%)"] == outcome_scores(own, truth, 5)[1]
    # the other levels and the Spearman rho use the default score
    for column in ("AUROC, 1+ (%)", "AUROC, 10+ (%)", "Spearman rho, 0+"):
        assert row[column] == plain[column], column
    assert row["Spearman rho, 3+"] == point_spearman(default, truth, 3)
    # the flags of the level are those of its own score
    assert (
        row["Sensitivity, 5+, top 10% (%)"]
        != plain["Sensitivity, 5+, top 10% (%)"]
    )
    # an array is the same as a LevelScores without a score of its own
    same = score_places(
        "M", 2021, CONDITIONS[0], truth, LevelScores(default), None, None, None
    )
    assert same == plain


def test_resampling_the_places_repeats_the_score_of_every_level():
    truth, default, own = toy_places()
    places = YearPlaces(
        truth, LevelScores(default, {5: own}), np.arange(40), None, None, None
    )
    multiplicity = np.arange(40) % 3
    taken = places.take(multiplicity)
    assert taken.score.at(5).tolist() == np.repeat(own, multiplicity).tolist()
    assert (
        taken.score.default.tolist()
        == np.repeat(default, multiplicity).tolist()
    )
    assert len(taken.truth) == len(taken.score.at(5))


def test_the_score_book_keeps_a_copy_of_the_scores_of_each_level():
    truth, default, own = toy_places()
    introduced = truth >= 1
    windows = {level: truth >= level for level in (1, 5, 10, 20)}
    book = ScoreBook(workers=1)
    score = LevelScores(default.copy(), {5: own.copy()})
    book.add(
        "M", 2021, truth, truth[introduced], score,
        score.map(lambda a: a[introduced]), windows_all=windows,
    )  # fmt: skip
    score.by_level[5][:] = 0  # the caller reuses its variable
    table = book.table().filter(pl.col("Evaluation year") == "2021")
    cases = table.filter(pl.col("Condition") == CONDITIONS[0])
    assert cases["AUROC, 5+ (%)"][0] == outcome_scores(own, truth, 5)[0]
    outbreak = table.filter(pl.col("Condition") == CONDITIONS[1])
    assert (
        outbreak["AUROC, 5+ (%)"][0]
        == outcome_scores(own[introduced], truth[introduced], 5)[0]
    )


def test_the_place_table_and_the_summary_carry_the_score_of_each_level():
    truth, default, own = toy_places()
    n = len(truth)
    introduced = truth >= 1
    windows = {level: truth >= level for level in (1, 5, 10, 20)}
    rng = np.random.default_rng(5)
    draws = rng.poisson(np.maximum(truth, 0.5) * 1.3, size=(100, n))
    book = ScoreBook(workers=1)
    score = LevelScores(default, {5: own, 10: own[::-1].copy()})
    book.add(
        "M", 2026, truth, truth[introduced], score,
        score.map(lambda a: a[introduced]), draws, draws[:, introduced],
        windows_all=windows,
    )  # fmt: skip
    book.add(
        "B", 2026, truth, truth[introduced], default, default[introduced],
        windows_all=windows,
    )  # fmt: skip
    yearly = book.table().filter(pl.col("Evaluation year") == "2026")
    frame = pl.DataFrame(
        {
            "year": np.full(n, 2026),
            "fips": [f"{i:05d}" for i in range(n)],
            "state": [f"S{i // 4}" for i in range(n)],
            "cluster": [i // 4 for i in range(n)],
            "county": [f"C{i}" for i in range(n)],
            "pop": np.full(n, 1000),
            "cases": truth,
            "cases_outbreak": truth,
            **{window_column(k): v for k, v in windows.items()},
        }
    )
    place_table = place_score_table(
        {2026: frame},
        {("M", 2026): (score, score), ("B", 2026): (default, default)},
        CONDITIONS,
        ["cluster", *[window_column(k) for k in windows]],
    )
    assert level_score_column(5, CONDITIONS[0], "M") in place_table.columns
    assert level_score_column(5, CONDITIONS[0], "B") not in place_table.columns
    assert (
        place_table[score_column(CONDITIONS[0], "M")].to_list()
        == default.tolist()
    )
    value_table = place_value_table(
        book.place_values, {2026: introduced}, CONDITIONS
    )
    table = single_year_summary(2026, place_table, value_table, 20, 7)
    # the models are those of the score columns, not of the level columns
    assert set(table["Model"]) == {"M", "B"}
    # the means are the scores of the year itself, level by level
    checked, worst = check_means(table, yearly, {"2026": [2026]})
    assert checked > 100 and worst < 1e-9
    m = table.filter(
        (pl.col("Model") == "M") & (pl.col("Condition") == CONDITIONS[0])
    )
    assert m["AUROC, 5+ (%)"][0] == pytest.approx(
        outcome_scores(own, truth, 5)[0]
    )


def test_a_model_without_levels_of_its_own_scores_by_its_default_score():
    truth, default, _ = toy_places()
    windows = {level: truth >= level for level in (1, 5, 10, 20)}
    for score in (default, LevelScores(default)):
        row = score_places(
            "M", 2021, CONDITIONS[0], truth, score, windows, None, None
        )
        assert row["AUROC, 10+ (%)"] == outcome_scores(default, truth, 10)[0]


@pytest.mark.parametrize("level", EVENT_LEVELS)
def test_the_mechanistic_outbreak_ranking_is_the_ranking_of_its_mean(level):
    # P(size >= k) of a Poisson rises with its mean: the matched score of the
    # outbreak cases would rank the places as the expected cases do
    mean = np.array([0.2, 5.0, 1.0, 40.0, 12.0])
    by_probability = np.argsort(poisson.sf(level - 1, mean))
    assert by_probability.tolist() == np.argsort(mean).tolist()


def test_the_outbreak_score_is_the_share_of_draws_with_the_level_ties_by_the_mean():
    # three places, four draws: 10+ outbreaks in 2, 0 and 2 of the draws; the
    # tie of the first and third is broken by the mean outbreak size
    size = np.array([[12, 3, 0], [11, 3, 14], [2, 3, 10], [0, 3, 30]])
    mean = size.mean(axis=0)
    score = statistical_outbreak_event_score(size, mean, 10)
    assert mean[2] > mean[0]
    assert score.tolist() == [2, 1, 3]


def test_the_outbreak_score_is_that_of_the_scores_of_a_model_with_draws():
    rng = np.random.default_rng(2)
    size = rng.poisson(rng.uniform(0.5, 20, 40), size=(300, 40))
    imports = rng.uniform(0.01, 0.9, size=size.shape)
    expected = (size * (1 - np.exp(-imports)) + imports).mean(axis=0)
    expected_outbreak = size.mean(axis=0)
    _, outbreak = statistical_event_scores(
        size, 1 - np.exp(-imports), imports, expected, expected_outbreak
    )
    for level in EVENT_LEVELS:
        assert (
            statistical_outbreak_event_score(
                size, expected_outbreak, level
            ).tolist()
            == outbreak.at(level).tolist()
        )


def test_the_multichain_probability_of_a_toy_place_is_the_hand_computed_one():
    # one place with 1 expected import in every draw, seeded with probability
    # 0.4, an outbreak of mean 0.5 per chain, level 3: P(n >= 3) + 0.4 [P(n = 0)
    # P(Poisson(0.5) >= 3) + P(n = 1) P(Poisson(0.5) >= 2) + P(n = 2)
    # P(Poisson(1.0) >= 1)], with P(n imports) = e^-1 / n!
    lam = np.ones((10, 1))
    moments = import_count_moments(np.full((10, 1), 0.4), lam, levels=(3,))
    e = np.exp(-1.0)
    by_hand = (
        1
        - e * 2.5
        + 0.4
        * (
            e * (1 - np.exp(-0.5) * (1 + 0.5 + 0.125))
            + e * (1 - np.exp(-0.5) * (1 + 0.5))
            + e / 2 * (1 - np.exp(-1.0))
        )
    )
    assert by_hand == pytest.approx(0.14220, abs=1e-5)
    exact = moments["tail"][3] + sum(
        moments["pmf"][n] * poisson.sf(3 - n - 1, max(n, 1) * 0.5)
        for n in (0, 1, 2)
    )
    assert exact[0] == pytest.approx(by_hand)
    # two places: the one with the higher probability gets the higher rank
    scores = multichain_event_scores(
        np.array([0.5, 3.0]),
        import_count_moments(
            np.full((10, 2), 0.4), np.ones((10, 2)), levels=(3,)
        ),
        np.array([1.0, 1.0]),
        levels=(3,),
    )
    assert scores.at(3).tolist() == [1.0, 2.0]


def test_the_multichain_probability_is_that_of_the_simulated_cases():
    rng = np.random.default_rng(8)
    lam = np.tile(np.array([0.2, 1.0, 3.0]), (200_000, 1))
    probability = np.tile(np.array([0.1, 0.5, 0.9]), (200_000, 1))
    mu = np.array([1.0, 2.0, 0.5])
    seeded = rng.random(lam.shape) < probability
    imports = rng.poisson(lam)
    # every import starts its own chain (one chain for a seeded place with no
    # import): after n imports, Poisson(max(n, 1) * mu)
    size = rng.poisson(np.maximum(imports, 1) * mu)
    moments = import_count_moments(probability, lam, levels=(5, 10))
    for level in (5, 10):
        simulated = (world_cases(size, seeded, imports)[1] >= level).mean(
            axis=0
        )
        exact = moments["tail"][level] + sum(
            moments["pmf"][n] * poisson.sf(level - n - 1, max(n, 1) * mu)
            for n in range(level)
        )
        standard_error = np.sqrt(simulated * (1 - simulated) / lam.shape[0])
        assert (
            np.abs(simulated - exact).max() < 4 * standard_error.max() + 1e-9
        )
        # and the function ranks the places by this probability
        scores = multichain_event_scores(
            mu, moments, np.zeros(3), levels=(level,)
        )
        assert (
            scores.at(level).tolist() == ranked_by(exact, np.zeros(3)).tolist()
        )


def test_the_mechanistic_outbreak_scores_rank_the_places_by_the_mean_with_ties_by_lower_coverage():
    from outbreak_size.event_scores import mechanistic_outbreak_event_scores
    from outbreak_size.mechanistic import ranking_order

    mean = np.array([0.2, 5.0, 5.0, 40.0, 12.0, 0.2])
    coverage = np.array([90.0, 80.0, 70.0, 85.0, 95.0, 90.0])
    scores = mechanistic_outbreak_event_scores(mean, coverage)
    want = -np.asarray(ranking_order(mean, coverage), dtype=float)
    assert scores.default.tolist() == want.tolist()
    # at every level the places are in the same order (places 0 and 5 tie in
    # both the mean and the coverage and share a rank)
    for level in EVENT_LEVELS:
        got = scores.at(level)
        assert np.array_equal(
            np.argsort(got, kind="stable"), np.argsort(want, kind="stable")
        )
        assert got[0] == got[5]
        # a higher mean has a higher score; equal means follow the lower coverage
        assert got[3] > got[4] > got[2] > got[1] > got[0]
