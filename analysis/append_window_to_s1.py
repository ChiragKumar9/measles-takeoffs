"""
Adds the window 2022-2026 to Supplementary Data S1: the rows of the equal-weight
window of table_window_validation.py (the headline statistical and mechanistic
models and the comparators, both conditions, each score with its lower and upper
95% bootstrap end) as rows with "Evaluation year" 2022-2026, next to the rows of
2021-2025 and 2022-2025 of table_model_performance_validation.py. The window is the
plain mean of the yearly scores, as the other windows of S1 are (2022-2025 from
the rolling validation, 2026 from the holdout of table_headline_2026_validation.py).
Also adds the rows of 2026 alone ("Evaluation year" 2026) of
table_headline_2026_validation.py: the headline models and the comparators only, as
the window has them. Only the scores of the window table and of the 2026 table have
values; the other columns of those rows are empty. Run after
table_model_performance_validation.py, table_headline_2026_validation.py and
table_window_validation.py; it replaces the rows of the window and of 2026 if they
are there, so it can be run again.
"""

import os

import polars as pl

S1_PATH = os.path.join(
    "figures", "supplemental_data_s1_county_level_prediction_scoring.csv"
)
WINDOW_PATH = os.path.join(
    "figures", "table_supplemental_window_2022_2026_validation.csv"
)
LABEL = "2022-2026"
HEADLINE_2026_PATH = os.path.join(
    "figures", "table_supplemental_headline_2026_validation.csv"
)
LABEL_2026 = "2026"
EQUAL_WEIGHT = "equal-weight"

if __name__ == "__main__":
    s1 = pl.read_csv(S1_PATH, schema_overrides={"Evaluation year": pl.String})
    window = pl.read_csv(WINDOW_PATH).filter(
        pl.col("window_definition").str.starts_with(EQUAL_WEIGHT)
    )
    rows = window.rename({"window": "Evaluation year"}).drop(
        "window_definition"
    )
    unknown = set(rows.columns) - set(s1.columns)
    if unknown:
        raise ValueError(
            f"columns of the window that S1 does not have: {unknown}"
        )
    rows_2026 = pl.read_csv(
        HEADLINE_2026_PATH, schema_overrides={"Evaluation year": pl.String}
    ).filter(pl.col("Evaluation year") == LABEL_2026)
    unknown = set(rows_2026.columns) - set(s1.columns)
    if unknown:
        raise ValueError(
            f"columns of the 2026 table that S1 does not have: {unknown}"
        )
    kept = s1.filter(~pl.col("Evaluation year").is_in([LABEL, LABEL_2026]))
    table = pl.concat(
        [
            kept,
            rows.select([c for c in s1.columns if c in rows.columns]),
            rows_2026.select(
                [c for c in s1.columns if c in rows_2026.columns]
            ),
        ],
        how="diagonal_relaxed",
    ).select(s1.columns)
    table.write_csv(S1_PATH)
    print(
        f"S1: {s1.height} rows -> {table.height} rows ({rows.height} rows of {LABEL} and "
        f"{rows_2026.height} rows of {LABEL_2026}, {s1.height - kept.height} replaced)"
    )
