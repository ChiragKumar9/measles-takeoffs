"""
The share of the cases that a model's highest-ranked places capture, over a window
of validation years (a score that outbreak_size.summary_scores does not give). It
reuses the bootstrap of summary_scores (the places of each year resampled by
cluster, on the split of the places with `level` cases or more against the
others) with the same draws.

Cases captured. The share (%) of the cases of a year that are in the places a
model ranks highest, by its mean (expected) cases, not by the probability of an
outcome level (that event-matched score ranks the places for the classification
metrics only): the top `share` of the places (ceil(share * places) places)
or the top k places. Places tied in the score are all in or all out: a tie that
crosses the cutoff is left out, as top_share_metrics does for the flags.
"""

import numpy as np
import polars as pl

from outbreak_size.county_scores import CONDITIONS, default_score, score_at
from outbreak_size.ranking import top_share_count
from outbreak_size.summary_scores import (
    LOWER,
    UPPER,
    stratified_multiplicity,
    summarize,
)

# the levels of cases of the scores of the window
WINDOW_LEVELS = (10, 20)
# the places captured: the top shares and the top numbers of places
CAPTURE_SHARES = (0.05, 0.10, 0.20)
CAPTURE_COUNTS = (30, 50, 100, 300)
# the level whose split of the places (those with that many cases or more against the
# others) the bootstrap of the cases captured resamples; the places are ranked by
# their mean cases (default_score), not by the event score of that level
CAPTURE_LEVEL = 10


def capture_column(share=None, count=None):
    if share is not None:
        return f"Cases captured, top {round(100 * share)}% of places (%)"
    return f"Cases captured, top {count} places (%)"


CAPTURE_COLUMNS = [capture_column(share=s) for s in CAPTURE_SHARES] + [
    capture_column(count=k) for k in CAPTURE_COUNTS
]


def capture_curve(score, cases):
    """The cases (not the share) captured by the top k places, for k = 1..n.
    Places with the same score are all in or all out (a block): a block counts
    from the k at which the whole block fits in the top k, so a block that
    crosses the cutoff is left out (the curve is a step function)."""
    score, cases = (
        np.asarray(score, dtype=float),
        np.asarray(cases, dtype=float),
    )
    order = np.argsort(-score, kind="stable")
    s, c = score[order], cases[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], len(s)]  # the place after the last of each block
    block_cases = np.cumsum(np.add.reduceat(c, starts))
    complete = np.searchsorted(
        ends, np.arange(1, len(s) + 1), side="right"
    )  # blocks whose end is within the top k
    return np.r_[0.0, block_cases][complete]


def cases_captured(score, cases):
    """{column: cases captured by the top places}, and the cases of the places."""
    curve = capture_curve(score, cases)
    n = len(curve)
    out = {}
    for share in CAPTURE_SHARES:
        out[capture_column(share=share)] = curve[top_share_count(share, n) - 1]
    for k in CAPTURE_COUNTS:
        out[capture_column(count=k)] = curve[min(k, n) - 1]
    return out, float(np.sum(cases))


def resampled(
    years, condition_index, seed, level, replicates, score_of=score_at
):
    """For each replicate, {year: (truth, score)} of the places resampled with the
    draws that summarize uses for that year and level; the score is
    score_of(score of the places, level): their score at `level` (the default), or
    the mean cases (default_score, as the cases captured rank the places)."""
    rngs = {
        y: np.random.default_rng([seed, condition_index, y, level + 1])
        for y in years
    }
    for _ in range(replicates):
        draw = {}
        for y, places in years.items():
            m = stratified_multiplicity(
                places.truth, places.cluster, rngs[y], level
            )
            draw[y] = (
                np.repeat(places.truth, m),
                np.repeat(score_of(places.score, level), m),
            )
        yield draw


def interval(point, boot):
    return (
        float(point),
        float(np.nanpercentile(boot, LOWER)),
        float(np.nanpercentile(boot, UPPER)),
    )


def captured_summary(years, windows, condition_index, seed, replicates):
    """The cases captured, for the years (label: the year), and for each window
    the mean of its years (every year the same weight). {label: {column: (value,
    lower, upper)}} with each window label followed by " mean". years:
    {year: YearPlaces} of all the places, whose truth is the cases that count
    (all cases, or the outbreak cases) and whose score ranks them: the mean
    (expected) cases of the model (default_score), while the bootstrap resamples
    the split of the places at CAPTURE_LEVEL cases of the condition. A year with no case that counts has no share: it is
    left out of the mean (NaN for its own row)."""

    def shares(draw):
        """{label: {column: %}} of one set of places (or a resample)."""
        by_year = {}
        for y, (truth, score) in draw.items():
            by_year[y] = cases_captured(score, truth)

        def percent(num, den):
            return 100 * num / den if den > 0 else np.nan

        out = {
            str(y): {
                c: percent(v, by_year[y][1]) for c, v in by_year[y][0].items()
            }
            for y in by_year
        }
        for label, window in windows.items():
            out[f"{label} mean"] = {
                c: np.nanmean(
                    [percent(by_year[y][0][c], by_year[y][1]) for y in window]
                )
                for c in CAPTURE_COLUMNS
            }
        return out

    point = shares(
        {y: (p.truth, default_score(p.score)) for y, p in years.items()}
    )
    boot = [
        shares(draw)
        for draw in resampled(
            years,
            condition_index,
            seed,
            CAPTURE_LEVEL,
            replicates,
            score_of=lambda score, level: default_score(score),
        )
    ]
    return {
        label: {
            c: interval(point[label][c], [b[label][c] for b in boot])
            for c in CAPTURE_COLUMNS
        }
        for label in point
    }


# the version of the cases captured: all the cases (imports included) of the
# places, ranked by the score of the all cases condition
CAPTURED_ALL = "cases_all_cases_ranking"
MEAN_DEFINITION = "equal-weight mean of the yearly scores"


PARTS = ("mean", "captured")


def window_task(task):
    """One part of the scores of one model and condition (the unit of work of a
    process of the pool; the parts are separate so that the results come one at a
    time). task: (part, model, condition, years, windows, replicates, seed,
    output columns), where part is one of PARTS and years is {year:
    summary_scores.YearPlaces}. Returns (part, model, condition, the result): for "mean"
    {(window, definition): {column: (value, lower, upper)}}, for "captured"
    {version: {label: ...}} (the all cases condition only)."""
    part, model, condition, years, windows, replicates, seed, columns = task
    index = CONDITIONS.index(condition)
    if part == "mean":
        mean = summarize(
            model,
            condition,
            years,
            windows,
            replicates,
            seed,
            index,
            WINDOW_LEVELS,
        )
        result = {
            (label, MEAN_DEFINITION): {c: mean[label][c] for c in columns}
            for label in windows
        }
    else:
        assert part == "captured" and condition == CONDITIONS[0]
        result = {
            CAPTURED_ALL: captured_summary(
                years, windows, index, seed, replicates
            ),
        }
    return part, model, condition, result


def wide_rows(model, condition, rows):
    """Rows of the output table: one per window and definition, with the three
    columns (value, lower, upper) of every score."""
    table = []
    for (label, definition), scores in rows.items():
        row = {
            "Model": model,
            "Condition": condition,
            "window": label,
            "window_definition": definition,
        }
        for column, (value, lower, upper) in scores.items():
            row[column] = value
            row[f"{column}, lower"] = lower
            row[f"{column}, upper"] = upper
        table.append(row)
    return table


def captured_rows(model, captured):
    table = []
    for version, by_label in captured.items():
        for label, scores in by_label.items():
            row = {"Model": model, "Version": version, "Evaluation": label}
            for column, (value, lower, upper) in scores.items():
                row[column] = value
                row[f"{column}, lower"] = lower
                row[f"{column}, upper"] = upper
            table.append(row)
    return table


def rows_frame(rows):
    return pl.from_dicts(rows, infer_schema_length=None)
