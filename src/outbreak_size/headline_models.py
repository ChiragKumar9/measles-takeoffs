"""
The headline models: the statistical model and the mechanistic model that are
chosen with analysis/06b_choose_headline_models.py after looking at the
tables of the model scoring, and that every script reads from
outputs/headline_models.json (06 --headline-2026, 07, the headline table of
2026, the discordance table and the figures). Nothing here chooses a model:
the choice is written down, so that a later run of the table
script (which can change the tables) does not silently change what the scripts
fit and score.

The mechanistic headline is the single-chain mechanistic model of one training
window (one outbreak per place). The model with the outbreaks of several chains
(one per import, outbreak_size.multichain) is a sensitivity analysis: S1 scores
it, but it is not a candidate for the headline and S2 does not rank it.
"""

import json
import os
from dataclasses import asdict, dataclass

import polars as pl

from outbreak_size.county_scores import CONDITIONS
from outbreak_size.model_designs import (
    DESIGNS_BY_NAME,
    START_YEARS,
    ModelDesign,
    start_year_of_model_name,
    trained_since,
)
from outbreak_size.model_selection import (
    MEAN_GAP_COLUMN,
    SELECTION_METRICS,
    SUMMARY_LABEL,
    YEARS,
)

HEADLINE_FILE_NAME = "headline_models.json"
CHOOSE_SCRIPT = "analysis/06b_choose_headline_models.py"
# the scores of S1 (the means over the years of the choice) shown next to
# the gaps of S2 when the models are listed
SHOWN_S1_COLUMNS = (
    "AUROC, 1+ (%)",
    "AUROC, 5+ (%)",
    "AUROC, 10+ (%)",
    "Average precision, 10+ (%)",
)


def mechanistic_model_names():
    """The names of the mechanistic models that can be the headline: the
    single-chain model of each training window."""
    return [
        "Mechanistic: MMR coverage" + trained_since(start_year)
        for start_year in START_YEARS
    ]


@dataclass(frozen=True)
class HeadlineModels:
    statistical: ModelDesign
    mechanistic: str  # its name in the tables of the scoring

    @property
    def mechanistic_start_year(self):
        return start_year_of_model_name(self.mechanistic)


def check_names(statistical, mechanistic):
    """Raises a ValueError if a name is not a model that can be the headline."""
    if statistical not in DESIGNS_BY_NAME:
        raise ValueError(
            f"{statistical!r} is not one of the {len(DESIGNS_BY_NAME)} "
            "statistical models of the table script"
        )
    if mechanistic not in mechanistic_model_names():
        raise ValueError(
            f"{mechanistic!r} cannot be the headline mechanistic model: the "
            f"choices are {mechanistic_model_names()}"
        )


def write_headline_models(path, statistical, mechanistic):
    """Writes the choice."""
    check_names(statistical, mechanistic)
    record = dict(
        statistical=dict(
            name=statistical, design=asdict(DESIGNS_BY_NAME[statistical])
        ),
        mechanistic=dict(name=mechanistic),
    )
    with open(path, "w") as f:
        json.dump(record, f, indent=2)


def read_headline_models(path):
    """The choice written by write_headline_models. Stops, saying which script
    to run, if there is none."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing: run {CHOOSE_SCRIPT} to choose the headline "
            "models from the tables of the model scoring"
        )
    with open(path) as f:
        record = json.load(f)
    statistical = record["statistical"]["name"]
    mechanistic = record["mechanistic"]["name"]
    check_names(statistical, mechanistic)
    design = DESIGNS_BY_NAME[statistical]
    assert asdict(design) == record["statistical"]["design"], (
        f"{statistical}: the recorded design is not the design of that "
        "name any more"
    )
    return HeadlineModels(
        statistical=design,
        mechanistic=mechanistic,
    )


def ask_choice(
    question, options, ask=input, show=print, listed=None, show_list=True
):
    """
    Asks for one of `options` (names): by its number in the list (1 to
    len(listed)) or by typing the name. `listed` are the options numbered, the
    first of them by default all, and `options` all that are accepted (by
    name). The list is printed with `show` unless `show_list` is False (when a
    table printed beforehand has numbered the same models). `ask` reads a line
    (input); the question is asked again until the answer is one of the
    options. Raises a SystemExit, saying so, if there is no more input.
    """
    listed = list(options) if listed is None else list(listed)
    if show_list:
        for number, option in enumerate(listed, start=1):
            show(f"  {number:2d}. {option}")
    while True:
        try:
            answer = ask(f"{question} ").strip()
        except EOFError:
            raise SystemExit(
                f"no answer to: {question} (run the script in a terminal, "
                "or give the models with --statistical and --mechanistic)"
            )
        if answer in options:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(listed):
            return listed[int(answer) - 1]
        show(
            f"  {answer!r} is not a number from 1 to {len(listed)} or the "
            "name of a model that can be chosen"
        )


def outcome_counts(counts):
    """Places scored and places with 1+, 5+ and 10+ cases in each year, from
    the table of outcome counts (the cases including imports)."""
    return counts.filter(pl.col("Condition") == CONDITIONS[0]).select(
        "Evaluation year",
        "Places scored",
        "Places with 1+ cases",
        "Places with 5+ cases",
        "Places with 10+ cases",
    )


def candidate_table(s1, s2, pool, limit=None):
    """
    The models of `pool` ("Statistical" or "Mechanistic") with their mean gap
    from the best of the pool over the years of the choice and their average precision for
    10+ cases in every year (S2), and the means of S1 over the same years, the
    smallest gap first (the first `limit` models if given).
    """
    means = s1.filter(
        (pl.col("Evaluation year") == SUMMARY_LABEL)
        & (pl.col("Condition") == CONDITIONS[0])
    ).select("Model", *SHOWN_S1_COLUMNS)
    yearly = [f"{SELECTION_METRICS[0]}, {year}" for year in YEARS]
    table = (
        s2.filter(pl.col("Pool") == pool)
        .select("Model", MEAN_GAP_COLUMN, *yearly)
        .join(means, on="Model", how="left", maintain_order="left")
        .sort(MEAN_GAP_COLUMN, maintain_order=True)
    )
    return table if limit is None else table.head(limit)


def short_name(model):
    """The name of a model of the tables without what the table around it
    already says (the pool) and with its training window abbreviated."""
    for old, new in (
        ("Statistical: ", ""),
        ("Mechanistic with multi-chain outbreaks: ", "multi-chain: "),
        ("Mechanistic: ", ""),
        (", trained on last two years", ", last two years"),
        (", trained since ", ", since "),
    ):
        model = model.replace(old, new)
    return model


def _number(value, decimals):
    return "-" if value is None else f"{value:.{decimals}f}"


def format_outcome_counts(counts):
    """The lines of a table of the places with cases in each year (outcome_
    counts)."""
    lines = [
        "year   places   with 1+ cases   5+   10+",
    ]
    for row in counts.iter_rows(named=True):
        lines.append(
            f"{row['Evaluation year']!s:<5}{row['Places scored']:>8}"
            f"{row['Places with 1+ cases']:>14}"
            f"{row['Places with 5+ cases']:>7}"
            f"{row['Places with 10+ cases']:>6}"
        )
    return lines


def format_candidates(table, numbered=None):
    """
    The lines of a text table of candidate_table: the mean gap from the best of
    the pool, the average precision for 10+ cases of each year (S2) and the means of S1 over
    the years of the choice. The models of `numbered` (all by default) have
    their number in the first column, in the order of the table, and are the
    ones that can be picked by number; the others have none.
    """
    models = table["Model"].to_list()
    numbered = models if numbered is None else list(numbered)
    names = [short_name(m) for m in models]
    width = max(len(name) for name in names)
    yearly = [f"{SELECTION_METRICS[0]}, {y}" for y in YEARS]
    s1_labels = ("AUROC 1+", "AUROC 5+", "AUROC 10+", "Average precision 10+")
    year_width = 5 * len(YEARS) + len(YEARS) - 1
    s1_widths = [max(9, len(label)) for label in s1_labels]
    s1_width = sum(s1_widths) + len(s1_labels) - 1
    header = (
        f"{'#':>2}  {'model':<{width}}  {'gap':>5}  "
        + " ".join(f"{y:>5}" for y in YEARS)
        + "  "
        + " ".join(f"{label:>{w}}" for label, w in zip(s1_labels, s1_widths))
    )
    caption = (
        f"{'':>2}  {'':<{width}}  {'S2':>5}  "
        f"{f'S2: {SELECTION_METRICS[0][:-4]} of each year':^{year_width}}  "
        f"{'S1 means ' + SUMMARY_LABEL:^{s1_width}}"
    )
    lines = [caption, header]
    for row, name in zip(table.iter_rows(named=True), names):
        number = (
            str(numbered.index(row["Model"]) + 1)
            if row["Model"] in numbered
            else ""
        )
        lines.append(
            f"{number:>2}  {name:<{width}}  "
            f"{_number(row[MEAN_GAP_COLUMN], 2):>5}  "
            + " ".join(f"{_number(row[c], 1):>5}" for c in yearly)
            + "  "
            + " ".join(
                f"{_number(row[c], 1):>{w}}"
                for c, w in zip(
                    (
                        "AUROC, 1+ (%)",
                        "AUROC, 5+ (%)",
                        "AUROC, 10+ (%)",
                        "Average precision, 10+ (%)",
                    ),
                    s1_widths,
                )
            )
        )
    return lines
