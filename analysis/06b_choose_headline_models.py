"""
Chooses the headline models: the statistical model that scripts 06
(--headline-2026) and 07 fit and the figures show, and the mechanistic model
that is scored beside it. The choice is made by whoever runs the script, from
the tables of table_model_performance_validation.py, and written to
outputs/headline_models.json, which every script that needs the models reads (no
script chooses a model by itself).

It prints the number of places with cases in each year (the scores of a year
with few places are not stable), the statistical models with the smallest
mean gap from the best of the pool in the average precision for 10+ cases over 2022-2025
(S2; every year weighted equally) and their scores (S1), and
the single-chain mechanistic models, then asks for the two models (the model
with the outbreaks of several chains, outbreak_size.multichain, is a
sensitivity analysis of S1 and cannot be the headline).

    uv run analysis/06b_choose_headline_models.py

The models can also be given, for a run without questions (the name of a model
as in S1 and S2):

    uv run analysis/06b_choose_headline_models.py --statistical "..." \\
        --mechanistic "..."
"""

import argparse
import os

import polars as pl

from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    ask_choice,
    candidate_table,
    check_names,
    format_candidates,
    format_outcome_counts,
    mechanistic_model_names,
    outcome_counts,
    read_headline_models,
    write_headline_models,
)
from outbreak_size.model_designs import select_best_statistical_model
from outbreak_size.model_selection import SELECTION_LEVEL, SUMMARY_LABEL

fig_dir = "figures"
output_dir = "outputs"
S1_FILE = os.path.join(
    fig_dir, "supplemental_data_s1_county_level_prediction_scoring.csv"
)
S2_FILE = os.path.join(
    fig_dir, "supplemental_data_s2_model_consistency_across_years.csv"
)
COUNTS_FILE = os.path.join(fig_dir, "table_supplemental_outcome_counts.csv")
LISTED = 10  # the statistical models listed with a number
HEADLINE_FILE = os.path.join(output_dir, HEADLINE_FILE_NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Choose the headline models from the tables of the scoring"
    )
    parser.add_argument(
        "--statistical", help="the name of the statistical model"
    )
    parser.add_argument(
        "--mechanistic", help="the name of the mechanistic model"
    )
    args = parser.parse_args()

    for table_file in (S1_FILE, S2_FILE, COUNTS_FILE):
        if not os.path.exists(table_file):
            raise FileNotFoundError(
                f"{table_file} is missing: run "
                "table_model_performance_validation.py first"
            )
    s1 = pl.read_csv(S1_FILE)
    s2 = pl.read_csv(S2_FILE)
    counts = pl.read_csv(COUNTS_FILE)

    # an existing choice is replaced only after the person running the script
    # confirms: show it first
    existing = os.path.exists(HEADLINE_FILE)
    before = None
    if existing:
        try:
            before = read_headline_models(HEADLINE_FILE)
        except (ValueError, KeyError, TypeError, AssertionError) as error:
            # a file that cannot be read must not stop a new choice
            print(f"{HEADLINE_FILE} cannot be read ({error!r}).\n")
        else:
            print(
                "The headline models now chosen:\n"
                f"  statistical: {before.statistical.name}\n"
                f"  mechanistic: {before.mechanistic}\n"
            )

    print("Places with cases, by year (the cases including imports):")
    print("\n".join(format_outcome_counts(outcome_counts(counts))))
    statistical = candidate_table(s1, s2, "Statistical")
    print(
        f"\nStatistical models, the smallest mean gap from the best of the "
        f"pool over {SUMMARY_LABEL} first (the first {LISTED} of "
        f"{statistical.height}; the gap is in average precision points for "
        f"{SELECTION_LEVEL}+ cases, every year weighted equally):"
    )
    listed_statistical = statistical["Model"].to_list()[:LISTED]
    print(
        "\n".join(
            format_candidates(statistical.head(LISTED), listed_statistical)
        )
    )
    mechanistic = candidate_table(s1, s2, "Mechanistic")
    # the mechanistic models, in the order of the table, that can be the
    # headline (the single-chain model of each window)
    selectable = [
        model
        for model in mechanistic["Model"].to_list()
        if model in mechanistic_model_names()
    ]
    print(
        "\nMechanistic models (the numbered ones can be the headline; the "
        "model with several chains is a sensitivity analysis):"
    )
    print("\n".join(format_candidates(mechanistic, selectable)))
    recommended = select_best_statistical_model(s2, s1)[0].name
    print(
        f"\nThe statistical model the table ranks first: {recommended}\n"
        "(a recommendation to look at, not a choice: the scores of the "
        f"years with few places with {SELECTION_LEVEL}+ cases move a model up "
        "or down)\n"
    )

    asked = args.statistical is None or args.mechanistic is None
    if args.statistical is not None:
        chosen_statistical = args.statistical
    else:
        print("Which statistical model is the headline?")
        chosen_statistical = ask_choice(
            "Number (of the table) or name:",
            statistical["Model"].to_list(),
            listed=listed_statistical,
            show_list=False,
        )
    if args.mechanistic is not None:
        chosen_mechanistic = args.mechanistic
    else:
        print("\nWhich mechanistic model is the headline?")
        chosen_mechanistic = ask_choice(
            "Number (of the table) or name:", selectable, show_list=False
        )
    check_names(chosen_statistical, chosen_mechanistic)
    print(
        f"\nHeadline statistical model: {chosen_statistical}\n"
        f"Headline mechanistic model: {chosen_mechanistic}"
    )
    if asked:
        try:
            verb = "Replace" if existing else "Write"
            answer = input(f"{verb} {HEADLINE_FILE}? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            raise SystemExit("nothing was written")
    if existing and not asked:
        # given on the command line: no question is asked, so say what goes
        print(
            "Replacing the earlier choice"
            + ("" if before is not None else " (it could not be read)")
        )
    os.makedirs(output_dir, exist_ok=True)
    write_headline_models(
        HEADLINE_FILE,
        chosen_statistical,
        chosen_mechanistic,
    )
    print(f"Wrote {HEADLINE_FILE}")
