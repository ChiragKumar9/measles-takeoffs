import numpy as np
import polars as pl
import pytest

from outbreak_size.county_scores import CONDITIONS
from outbreak_size.model_selection import (
    LARGEST_GAP_COLUMN,
    MEAN_GAP_COLUMN,
    MEAN_SCORE_COLUMN,
    best_of_pool,
    consistency_table,
    rank_models,
)

YEARS = (2021, 2022, 2023, 2024, 2025)
# the score that selects (the average precision for 10+ cases of the cases including imports), by model and year
SCORE10 = {
    "Statistical: A": [0.9, 0.6, 0.5, 0.7, 0.75],
    "Statistical: B": [0.8, 0.9, 0.6, 0.6, 0.65],
    "Statistical: C": [0.7, 0.7, 0.9, 0.8, 0.85],
    "Mechanistic: M1": [0.5, 0.3, 0.2, 0.4, 0.45],
    "Mechanistic: M2": [0.6, 0.2, 0.3, 0.5, 0.35],
    "Mechanistic: M3": [0.4, 0.1, 0.1, 0.2, 0.25],
    "Vaccine coverage rank order": [0.1, 0.1, 0.1, 0.1, 0.1],
    "Population size rank order": [0.3, 0.3, 0.3, 0.3, 0.3],
}
POOLS = {
    "Statistical": ["Statistical: A", "Statistical: B", "Statistical: C"],
    "Mechanistic": ["Mechanistic: M1", "Mechanistic: M2", "Mechanistic: M3"],
}
PASS_FORWARD = {"Statistical": 1, "Mechanistic": 2}
COMPARATORS = {
    "Vaccine coverage ranking": "Vaccine coverage rank order",
    "Population size ranking": "Population size rank order",
}


def toy_table(score10=SCORE10, tiebreak10=None):
    """A table of scores with the columns the selection reads. The average precision for
    10+ cases is the score that selects; the other scores are fixed functions
    of it (the AUROC for 10+ cases, the second key, a tenth of it, the average precision for
    5+ a point lower, the AUROC for 5+ a twentieth), and the outbreak cases
    score half a point higher."""
    rows = []
    for model, values in score10.items():
        for year, s10 in zip(YEARS, values):
            t10 = (
                s10 / 10
                if tiebreak10 is None
                else tiebreak10[model][year - 2021]
            )
            for condition, shift in zip(CONDITIONS, (0.0, 0.5)):
                rows.append(
                    {
                        "Model": model,
                        "Evaluation year": str(year),
                        "Condition": condition,
                        "Average precision, 10+ (%)": s10 + shift,
                        "AUROC, 10+ (%)": t10 + shift,
                        "Average precision, 5+ (%)": s10 - 1 + shift,
                        "AUROC, 5+ (%)": s10 / 20 + shift,
                    }
                )
    return pl.from_dicts(rows)


def test_ranks_share_a_rank_when_every_key_ties_and_break_ties_by_the_next():
    keys = {
        "a": (0.9, 0.1),
        "b": (0.9, 0.2),  # the same first key as a, a better second key
        "c": (0.8, 0.5),
        "d": (0.8, 0.5),  # the same as c on every key
        "e": (-np.inf, 0.9),  # a missing first score ranks last
    }
    assert rank_models(keys) == {"b": 1, "a": 2, "c": 3, "d": 3, "e": 5}


def test_consistency_of_every_model_with_the_best_of_its_pool():
    out = consistency_table(toy_table(), POOLS, PASS_FORWARD, COMPARATORS)
    stat = out.filter(pl.col("Pool") == "Statistical")
    # best score of the pool by year: 0.9 (A), 0.9 (B), 0.9 (C), 0.8 (C), 0.85 (C)
    # gaps: A 0, 0.3, 0.4, 0.1, 0.1; B 0.1, 0, 0.3, 0.2, 0.2; C 0.2, 0.2, 0, 0, 0
    # the summary is over 2022-2025: the mean gaps are A 0.225, B 0.175 and
    # C 0.05, and the models are sorted by those
    assert stat["Model"].to_list() == [
        "Statistical: C",
        "Statistical: B",
        "Statistical: A",
    ]
    a = stat.filter(pl.col("Model") == "Statistical: A")
    assert a[MEAN_GAP_COLUMN].item() == pytest.approx(0.225)
    assert a[LARGEST_GAP_COLUMN].item() == pytest.approx(0.4)
    assert a[MEAN_SCORE_COLUMN].item() == pytest.approx(0.6375)
    b = stat.filter(pl.col("Model") == "Statistical: B")
    assert b[MEAN_GAP_COLUMN].item() == pytest.approx(0.175)
    c0 = stat.filter(pl.col("Model") == "Statistical: C")
    assert c0[MEAN_GAP_COLUMN].item() == pytest.approx(0.05)
    # no column of S2 depends on the places with cases: S2 alone gives the best model
    assert not any(
        "event" in c.lower() or "Places with" in c for c in out.columns
    )
    # 2021 is in the per-year columns but not in the summary
    assert a["Gap from the best of the pool, 2021"].item() == pytest.approx(0)
    assert [a[f"Selection rank, {y}"].item() for y in YEARS] == [1, 3, 3, 2, 2]
    # one place passed forward, over the 5 years: A is first only in 2021
    assert a["Years passed forward (of 5)"].item() == 1
    # the flags per year: A (ranks 1, 3, 3, 2, 2) was passed forward from 2021 only
    assert a["Passed forward from 2021"].item() is True
    assert a["Passed forward from 2022"].item() is False
    assert a["Passed forward from 2025 (not scored later)"].item() is False
    # the mechanistic pool passes two: M3 is always last, so M1 is in the top two every year
    m1_flags = out.filter(pl.col("Model") == "Mechanistic: M1")
    assert m1_flags["Passed forward from 2023"].item() is True
    # comparators have no flags
    assert (
        out.filter(pl.col("Model") == "Population size rank order")[
            "Passed forward from 2021"
        ].item()
        is None
    )
    c = stat.filter(pl.col("Model") == "Statistical: C")
    assert c["Years passed forward (of 5)"].item() == 3
    # the mechanistic pool passes two forward
    m1 = out.filter(pl.col("Model") == "Mechanistic: M1")
    assert m1["Years passed forward (of 5)"].item() == 5
    # the comparators have their score only
    pop = out.filter(pl.col("Model") == "Population size rank order")
    assert pop[MEAN_SCORE_COLUMN].item() == pytest.approx(0.3)
    assert pop[MEAN_GAP_COLUMN].item() is None


# --- the best model of a pool ---------------------------------------------------


def test_the_best_of_a_pool_depends_on_the_years_the_gap_is_taken_over():
    # X is the best in 2021 only; Y is the best in every later year
    score = {
        "Statistical: X": [0.9, 0.5, 0.5, 0.5, 0.5],
        "Statistical: Y": [0.45, 0.6, 0.6, 0.6, 0.6],
    }
    pools = {"Statistical": list(score)}
    s3 = consistency_table(toy_table(score), pools, {"Statistical": 1}, {})
    # mean gap over 2021-2025: X 0.08, Y 0.09; over 2022-2025: X 0.1, Y 0
    assert best_of_pool(s3, "Statistical", YEARS) == "Statistical: X"
    assert best_of_pool(s3, "Statistical", YEARS[1:]) == "Statistical: Y"


def test_two_models_with_the_same_mean_gap_are_an_error():
    score = {"Statistical: X": [0.9] * 5, "Statistical: Y": [0.9] * 5}
    s3 = consistency_table(
        toy_table(score), {"Statistical": list(score)}, {"Statistical": 1}, {}
    )
    with pytest.raises(ValueError, match="tie"):
        best_of_pool(s3, "Statistical", YEARS)


def test_the_models_passed_forward_include_every_tie_at_the_last_place():
    # c and d tie on every score; with 3 to pass forward, d comes along (4 passed forward)
    score = {
        "Statistical: A": [0.9] * 5,
        "Statistical: B": [0.8] * 5,
        "Statistical: C": [0.7] * 5,
        "Statistical: D": [0.7] * 5,
        "Statistical: E": [0.6] * 5,
    }
    pools = {"Statistical": list(score)}
    table = toy_table(score)
    for n, expected in ((3, 4), (2, 2), (4, 4), (5, 5)):
        out = consistency_table(table, pools, {"Statistical": n}, {})
        assert int(out["Passed forward from 2021"].sum()) == expected, n


def test_the_mean_gap_leaves_out_a_year_without_a_score():
    # a model with no score in 2025 (NaN) has its mean gap over the other years:
    # A's gaps 2022-2024 are 0.3, 0.4 and 0.1
    score = {m: list(v) for m, v in SCORE10.items()}
    score["Statistical: A"][4] = float("nan")
    out = consistency_table(toy_table(score), POOLS, PASS_FORWARD, COMPARATORS)
    a = out.filter(pl.col("Model") == "Statistical: A")
    assert a[MEAN_GAP_COLUMN].item() == pytest.approx((0.3 + 0.4 + 0.1) / 3)


def test_a_year_without_a_score_for_10_cases_ranks_the_models_on_5_cases():
    # no model has an average precision or AUROC for 10+ cases in 2022 (no place has that
    # many cases): the models tie on the first two keys, so the average precision for 5+
    # cases orders them (a point below the average precision for 10+ of the toy table:
    # B 0.9, C 0.7, A 0.6 in the toy), and the year has no gap: it is left out of the mean gap
    table = toy_table().with_columns(
        [
            pl.when(pl.col("Evaluation year") == "2022")
            .then(None)
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("Average precision, 10+ (%)", "AUROC, 10+ (%)")
        ]
    )
    out = consistency_table(table, POOLS, PASS_FORWARD, COMPARATORS)
    stat = out.filter(pl.col("Pool") == "Statistical")
    ranks = {
        m: stat.filter(pl.col("Model") == m)["Selection rank, 2022"].item()
        for m in POOLS["Statistical"]
    }
    assert ranks == {
        "Statistical: B": 1,
        "Statistical: C": 2,
        "Statistical: A": 3,
    }
    a = stat.filter(pl.col("Model") == "Statistical: A")
    assert a["Gap from the best of the pool, 2022"].item() is None or np.isnan(
        a["Gap from the best of the pool, 2022"].item()
    )
    # the mean gap is over 2023-2025: 2022 has no gap
    assert a[MEAN_GAP_COLUMN].item() == pytest.approx((0.4 + 0.1 + 0.1) / 3)


def test_the_models_are_ranked_by_the_average_precision_for_10_cases_before_the_auroc():
    # Y has the better average precision for 10+ cases (the first key) every year, X the
    # better AUROC for 10+ cases (the second key): Y ranks first
    score = {"Statistical: X": [0.5] * 5, "Statistical: Y": [0.6] * 5}
    auroc = {"Statistical: X": [0.9] * 5, "Statistical: Y": [0.1] * 5}
    out = consistency_table(
        toy_table(score, tiebreak10=auroc),
        {"Statistical": list(score)},
        {"Statistical": 1},
        {},
    )
    ranks = {
        m: out.filter(pl.col("Model") == m)["Selection rank, 2025"].item()
        for m in score
    }
    assert ranks == {"Statistical: Y": 1, "Statistical: X": 2}
    assert (
        out.filter(pl.col("Pool") == "Statistical")["Model"][0]
        == "Statistical: Y"
    )
    assert out.filter(pl.col("Model") == "Statistical: Y")[
        MEAN_SCORE_COLUMN
    ].item() == pytest.approx(0.6)
