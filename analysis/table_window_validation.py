"""
The headline models over the window 2022-2026: the scores of the rolling validation
(2022-2025, trained as in 06_rolling_validation.py) and of the holdout 2026
(`06_rolling_validation.py --headline-2026`), each with the lower and upper end of a
95% interval from the bootstrap of the places that S1 uses (by cluster, a state joined
to the states of an outbreak that crosses its border, each score on its own split of
the places with its level of cases or more against the others;
outbreak_size.summary_scores). The models are the headline statistical and
mechanistic models (outputs/headline_models.json, chosen with
06b_choose_headline_models.py) and the comparators that need no fit: the rankings by
vaccine coverage, prior cases and population, and the import model alone.

Every year is scored as table_model_performance_validation.py scores the years of S1
(2022-2025) and as table_headline_2026_validation.py scores 2026 (the same places,
the same imports drawn for the places, the same scores, the same draws of the
bootstrap for a year: the intervals of a single year here are those of those
tables). The window gives, for both conditions of county_scores.CONDITIONS:

- the equal-weight mean of the yearly scores (each year the same weight, a year with
  no place of the level of a score left out of it, as S1 does), with the interval of
  the bootstrap of the places in every year.

It also gives the share of the cases of each year in the places that each model
ranks highest, over all the places (not only those with a case): the top 5%, 10% and
20% of the places and the top 30, 50, 100 and 300 places, for each year, the mean of
the years (a year with no case that counts is left out), with the interval of the
same bootstrap (each
year resampled on the split of its places with 10+ cases against the others). The
cases counted are all the cases, imports included (Version cases_all_cases_ranking), and
the places are ranked by the mean (expected) cases of the all cases condition. The ranking is the mean cases, not the probability of 10+ cases: that
event-matched score is for the classification metrics and the flags only. Places tied
that cross a cutoff are left out (all or nothing), as the flags of county_scores do.

The scores of every place are made once, and before the bootstrap starts this script
also writes what the discordance figure (figure_supplemental_flag_discordance.py) reads:
the curves of the cases captured among all the places (point estimates, for every
model, each year, the mean of the years and 2026 alone), and, to outputs/, the places
of the discordance figure (flag_discordance_places.csv: the places with 10+ cases, the
top 20% of all places flagged, see outbreak_size.flag_discordance) and the places with
a case of the concentration curve of the outbreak cases (outbreak_concentration_places.csv).

Run after 06b_choose_headline_models.py, 06_rolling_validation.py (2022-2025) and
`06_rolling_validation.py --headline-2026`, and after 00, 01, 05 and 08 (as the two
scripts above); `--replicates` for fewer than 1000 for a quick look. Writes
table_supplemental_window_2022_2026_validation.csv,
table_supplemental_cases_captured_2022_2026.csv and
table_supplemental_cases_captured_curves_2022_2026.csv to the output folder (figures).
"""

import argparse
import gc
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from numpyro import enable_x64

enable_x64()
import jax.numpy as jnp
import yaml

from outbreak_size.county_scores import (
    CONDITIONS,
    ScoreBook,
    copy_score,
    default_score,
    subset_score,
)
from outbreak_size.event_scores import (
    import_count_moments,
    mechanistic_event_scores,
    mechanistic_outbreak_event_scores,
    statistical_event_scores,
)
from outbreak_size.flag_discordance import (
    CONCENTRATION_FILE_NAME,
    COVARIATES,
    LEVEL,
    MECHANISTIC_SCORE,
    PLACES_FILE_NAME,
    POPULATION_SCORE,
    PRIOR_CASES_SCORE,
    STATISTICAL_SCORE,
    concentration_places,
    discordance_places,
)
from outbreak_size.future_seeding import (
    county_scoring_seeding,
    county_worlds,
    world_cases,
)
from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    read_headline_models,
)
from outbreak_size.importation import expected_case_draws
from outbreak_size.model_designs import (
    statistical_model_name,
    training_years,
)
from outbreak_size.model_selection import (
    COVERAGE_RANK_MODEL_NAME,
    IMPORT_MODEL_NAME,
    POPULATION_RANK_MODEL_NAME,
    PRIOR_CASES_MODEL_NAME,
)
from outbreak_size.outbreak_clusters import place_file_clusters
from outbreak_size.place_scores import (
    level_score_column,
    place_score_table,
    place_value_table,
    score_column,
)
from outbreak_size.poisson import LIKELIHOODS
from outbreak_size.prior_cases import place_key, prior_cases_score
from outbreak_size.ranking import top_share_count
from outbreak_size.samples_io import load_samples
from outbreak_size.summary_scores import (
    check_means,
    value_groups,
    window_column,
    year_places,
)
from outbreak_size.validation import (
    keep_rows,
    validation_file_name,
    variant_file_suffix,
)
from outbreak_size.window_scores import (
    CAPTURED_ALL,
    PARTS,
    capture_curve,
    captured_rows,
    rows_frame,
    wide_rows,
    window_task,
)
from outbreak_size.year_rows import validation_year_rows

data_dir = "data"
output_dir = "outputs"

YEARS = [2022, 2023, 2024, 2025, 2026]
HOLDOUT_YEAR = 2026
WINDOWS = {"2022-2026": YEARS}
WORKERS = 4
# the scores of the output (columns of county_scores.score_places)
COLUMNS = [
    "AUROC, 10+ (%)",
    "Average precision, 10+ (%)",
    "Sensitivity, 10+, top 20% (%)",
    "Specificity, 10+, top 20% (%)",
    "PPV, 10+, top 20% (%)",
    "NPV, 10+, top 20% (%)",
    "Sensitivity, 10+, top 10% (%)",
    "Specificity, 10+, top 10% (%)",
    "PPV, 10+, top 10% (%)",
    "AUROC, 20+ (%)",
    "Average precision, 20+ (%)",
    "Sensitivity, 20+, top 20% (%)",
]

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]


def read_cases(suffix):
    """The observed cases of the analysis dataset and the counties without
    vaccine data (the files of the validation years, or their `_with_2026`
    versions): the cases of every county-year with a case keyed like the places
    (for the prior cases) and the places of 2021 on, with their key."""
    analysis = pl.read_csv(
        os.path.join(data_dir, f"analysis_dataset{suffix}.csv"),
        schema_overrides={"fips": pl.String},
    )
    missing_all = pl.read_csv(
        os.path.join(data_dir, f"missing_counties{suffix}.csv"),
        schema_overrides={"fips": pl.String},
    )
    case_history = pl.concat(
        [
            frame.select("state", "county", "fips", "year", "cases")
            for frame in (analysis, missing_all)
        ]
    ).with_columns(
        place=place_key(pl.col("fips"), pl.col("state"), pl.col("county"))
    )
    analysis = pl.concat(
        [analysis, missing_all.filter(pl.col("year") >= 2021)],
        how="diagonal_relaxed",
    ).with_columns(
        state_county_year=pl.when(pl.col("fips").str.len_chars() == 5)
        .then(pl.concat_str([pl.col("fips"), pl.col("year")], separator="_"))
        .otherwise(
            pl.concat_str(
                [pl.col("state"), pl.col("county"), pl.col("year")],
                separator="_",
            )
        )
    )
    return analysis, case_history


def read_importation():
    """The importation probabilities with their samples."""
    import_df = pl.read_csv(
        os.path.join(output_dir, "empirical_importation_probability.csv"),
        schema_overrides={"fips": pl.String},
    )
    with open(
        os.path.join(
            output_dir, "empirical_importation_probability_samples.pkl"
        ),
        "rb",
    ) as f:
        probability_samples = pickle.load(f)
    with open(
        os.path.join(output_dir, "empirical_importation_count_samples.pkl"),
        "rb",
    ) as f:
        count_samples = pickle.load(f)
    return import_df.with_columns(
        importation_probability_samples=pl.Series(probability_samples),
        expected_importations_samples=pl.Series(count_samples),
    )


def stack_samples(places, column):
    """The samples of every place in a column, as [n_draws, n_places]."""
    return np.vstack(list(places[column].to_numpy())).T.astype(np.float32)


def score_year(year, headline, import_df, adjacency_data, cases):
    """The place table and the value table (outbreak_size.place_scores) of the
    models of `year`, with the scores of every place, as the table scripts build
    them for one year. A year before the holdout is a validation fold trained
    on the years before it, as in S1; the holdout year is the 2026 fold."""
    analysis, case_history = cases
    design = headline.statistical
    years = training_years(design.start_year, year)
    assert years[-1] == year - 1
    model_name = statistical_model_name(
        design.covariates, design.spatial, design.pooled, design.start_year
    )
    mechanistic_years = training_years(headline.mechanistic_start_year, year)
    assert mechanistic_years[-1] == year - 1

    places, keep = validation_year_rows(
        year, output_dir, import_df, analysis, list(COVARIATES)
    )
    true = np.array([int(t) for t in places["cases"].to_numpy()])
    true_outbreak = np.array(
        [int(t) for t in places["cases_outbreak"].to_numpy()]
    )
    introduced = true >= 1
    # the "any window" outcomes are not in the output; the year's own are used
    window_all = {level: true >= level for level in (1, 5, 10, 20)}

    # the headline statistical model
    samples = keep_rows(
        load_samples(
            os.path.join(
                output_dir,
                validation_file_name(
                    years,
                    design.pooled,
                    design.spatial,
                    design.covariates
                    + variant_file_suffix(
                        params["validation_likelihood"],
                        params["covariate_scale"],
                    ),
                    GLOBALS_PRIOR_SD,
                ),
            )
        ),
        keep,
        "validation draws",
    )
    raw_expected_imports = stack_samples(
        places, "expected_importations_samples"
    )
    raw_probability = stack_samples(places, "importation_probability_samples")

    def seed_year(mean_outbreak_size):
        """(probability that each place is seeded, expected imports, seeded,
        imports) of the year for a model with this expected outbreak size per
        place: script 08's importation draws as they are up to 2025, the
        seeding of the year for 2026 (outbreak_size.future_seeding); the
        imports of the worlds are the same for every model."""
        probability, expected_imports = county_scoring_seeding(
            year,
            raw_probability,
            raw_expected_imports,
            data_dir,
            params["future_seeding"],
            params["seed"],
            risk=mean_outbreak_size,
        )
        seeded, imports = county_worlds(
            probability, expected_imports, params["seed"], year
        )
        return probability, expected_imports, seeded, imports

    mean_statistical = np.asarray(jnp.mean(samples, axis=0))
    import_probability, expected_imports, seeded, imports = seed_year(
        mean_statistical
    )
    draws_all = world_cases(samples, seeded, imports)[1]
    expected_cases = expected_case_draws(
        samples, import_probability, expected_imports
    ).mean(axis=0)
    cases_score, outbreak_score = statistical_event_scores(
        samples,
        import_probability,
        expected_imports,
        expected_cases,
        mean_statistical,
    )

    scores = ScoreBook()
    place_scores = {}

    def add(
        name,
        score_all,
        score_outbreak,
        draws_all=None,
        draws_outbreak=None,
        forecast_all=None,
    ):
        place_scores[(name, year)] = (
            copy_score(score_all),
            copy_score(score_outbreak),
        )
        scores.add(
            name,
            year,
            true,
            true_outbreak[introduced],
            score_all,
            subset_score(score_outbreak, introduced),
            draws_all,
            None
            if draws_outbreak is None
            else np.asarray(draws_outbreak)[:, introduced],
            windows_all=window_all,
            forecast_all=forecast_all,
        )

    add(
        model_name,
        cases_score,
        outbreak_score,
        draws_all,
        samples,
        forecast_all=expected_cases,
    )
    del samples, draws_all
    gc.collect()

    # the headline mechanistic model
    mechanistic_file = load_samples(
        os.path.join(
            output_dir,
            f"predictive_final_outbreak_size_predictions_{mechanistic_years}.npz",
        )
    )
    mechanistic_samples = keep_rows(
        mechanistic_file["cases"], keep, "mechanistic draws"
    )
    mechanistic_mean = np.asarray(
        keep_rows(mechanistic_file["mean"], keep, "mechanistic mean")[0],
        dtype=float,
    )
    mechanistic_coverage = np.asarray(
        keep_rows(mechanistic_file["coverage"], keep, "mechanistic coverage")[
            0
        ],
        dtype=float,
    )
    (
        mechanistic_probability,
        mechanistic_imports_expected,
        mechanistic_seeded,
        mechanistic_imports,
    ) = seed_year(mechanistic_mean)
    mechanistic_expected_cases = expected_case_draws(
        mechanistic_samples,
        mechanistic_probability,
        mechanistic_imports_expected,
    ).mean(axis=0)
    mechanistic_cases_score = mechanistic_event_scores(
        mechanistic_mean,
        import_count_moments(
            mechanistic_probability, mechanistic_imports_expected
        ),
        mechanistic_expected_cases,
    )
    mechanistic_draws_all = world_cases(
        mechanistic_samples, mechanistic_seeded, mechanistic_imports
    )[1]
    add(
        headline.mechanistic,
        mechanistic_cases_score,
        mechanistic_outbreak_event_scores(
            mechanistic_mean, mechanistic_coverage
        ),
        mechanistic_draws_all,
        mechanistic_samples,
        forecast_all=mechanistic_expected_cases,
    )
    del mechanistic_samples
    gc.collect()

    # the rankings that predict no cases, and the import model alone
    prior_cases = prior_cases_score(
        case_history,
        places.select(
            place_key(pl.col("fips"), pl.col("state"), pl.col("county")).alias(
                "place"
            )
        )["place"],
        year,
    )
    for rank_name, rank_score in (
        (COVERAGE_RANK_MODEL_NAME, -mechanistic_coverage),
        (POPULATION_RANK_MODEL_NAME, places["pop"].to_numpy().astype(float)),
        (PRIOR_CASES_MODEL_NAME, prior_cases),
    ):
        add(rank_name, rank_score, rank_score)
    import_score = np.asarray(expected_imports, dtype=float).mean(axis=0)
    add(
        IMPORT_MODEL_NAME,
        import_score,
        import_score,
        draws_all=imports,
        forecast_all=import_score,
    )

    # the place table of the bootstrap: the cluster of each place is its state,
    # joined to the states of an outbreak that crosses a border
    kept = places.with_columns(
        [pl.Series(window_column(level), v) for level, v in window_all.items()]
    )
    kept = kept.with_columns(
        pl.Series("cluster", place_file_clusters(kept, adjacency_data))
    )
    place_table = place_score_table(
        {year: kept},
        place_scores,
        CONDITIONS,
        [
            *COVARIATES,
            *[window_column(level) for level in window_all],
            "cluster",
        ],
    )
    value_table = place_value_table(
        scores.place_values, {year: introduced}, CONDITIONS
    )
    yearly = scores.table().filter(
        pl.col("Evaluation year").cast(pl.String) == str(year)
    )
    return place_table, value_table, yearly


def build_tasks(years, windows, replicates, models=None):
    """The unit of work for each model and condition: the places of every year
    in `years`. Returns the tasks, the yearly scores (to check the means) and the
    place table of every year (the scores of every place, `score_year`)."""
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    print(f"Headline statistical model: {headline.statistical.name}")
    print(f"Headline mechanistic model: {headline.mechanistic}")
    import_df = read_importation()
    adjacency_data = pl.read_csv(
        os.path.join(data_dir, "county_adjacencies.txt"),
        separator="|",
        schema_overrides={
            "County GEOID": pl.String,
            "Neighbor GEOID": pl.String,
        },
    )
    cases = {
        suffix: read_cases(suffix) for suffix in {suffix_of(y) for y in years}
    }
    year_places_by_model, yearly = {}, []
    place_tables = {}
    for year in years:
        place_table, value_table, yearly_year = score_year(
            year,
            headline,
            import_df,
            adjacency_data,
            cases[suffix_of(year)],
        )
        place_tables[year] = place_table
        groups = value_groups(value_table)
        prefix = f"{CONDITIONS[0]} | "
        for model in [
            c[len(prefix) :]
            for c in place_table.columns
            if c.startswith(prefix)
        ]:
            for condition in CONDITIONS:
                year_places_by_model.setdefault((model, condition), {})[
                    year
                ] = year_places(place_table, groups, model, condition, year)
        yearly.append(yearly_year)
        print(f"built {year}", flush=True)
        gc.collect()
    tasks = [
        (
            model,
            condition,
            by_year,
            windows,
            replicates,
            params["seed"],
            COLUMNS,
        )
        for (model, condition), by_year in year_places_by_model.items()
        if models is None or model in models
    ]
    return tasks, pl.concat(yearly, how="diagonal_relaxed"), place_tables


# the shares of the places flagged of the curves of the cases captured: 0.1% to 30%,
# every 0.1%
CURVE_SHARES = np.round(np.arange(1, 301) / 1000, 3)
CURVES_FILE = "table_supplemental_cases_captured_curves_2022_2026.csv"
MEAN_LABEL = "2022-2026 mean"


def shares_captured(truth, score):
    """The % of the cases captured by the top `CURVE_SHARES` of the places, or NaN
    where the year has no case that counts."""
    curve = capture_curve(score, truth)
    n, total = len(curve), float(np.sum(truth))
    if total <= 0:
        return np.full(len(CURVE_SHARES), np.nan)
    ks = np.array([top_share_count(share, n) for share in CURVE_SHARES])
    return 100 * curve[ks - 1] / total


def captured_curves(tasks):
    """The curves of the cases captured among all the places, for every model
    (the all cases condition's tasks), each year, the mean of the years (every year
    the same weight, a year with no case that counts left out) and the last year
    alone (its own row): the table the discordance figure draws (the version of the
    cases captured table, window_scores.CAPTURED_ALL)."""
    rows = []
    for model, condition, by_year, *_ in tasks:
        if condition != CONDITIONS[0]:
            continue
        # truth: the cases that count; score: the mean cases (the ranking)
        years = {
            y: (p.truth, default_score(p.score)) for y, p in by_year.items()
        }
        curves = {y: shares_captured(*years[y]) for y in YEARS}
        curves[MEAN_LABEL] = np.nanmean(
            np.stack([curves[y] for y in YEARS]), axis=0
        )
        for label, curve in curves.items():
            rows.append(
                pl.DataFrame(
                    {
                        "Model": model,
                        "Version": CAPTURED_ALL,
                        "Evaluation": str(label),
                        "Share of the places flagged (%)": 100 * CURVE_SHARES,
                        "Cases captured (%)": curve,
                    }
                )
            )
    return pl.concat(rows).with_columns(pl.col(pl.Float64).round(4))


def discordance_inputs(place_tables, headline):
    """(the places of the discordance figure, the places of the concentration
    curve), from the place table of every year: the all cases scores for 10+ cases
    of the two headline models flag the top 20% of all places (flag_discordance.
    discordance_places; a classification flag, so the probability of 10+ cases) and
    the mean outbreak cases of the places with a case rank them for the concentration
    of the outbreak cases (concentration_places; a ranking, so the mean cases, not the
    probability of an outcome level). Places tied
    at the cutoff are all flagged or all left out, a tie that crosses the cutoff
    being left out, as in the table (outbreak_size.flag_discordance.top_share_flags)."""
    design = headline.statistical
    statistical = statistical_model_name(
        design.covariates, design.spatial, design.pooled, design.start_year
    )

    def frame(condition, mean_cases=False):
        """The places with the score of each headline model: its probability of LEVEL
        cases (the classification flags), or its mean cases (the rankings)."""

        def model_score(model):
            if mean_cases:
                return score_column(condition, model)
            return level_score_column(LEVEL, condition, model)

        parts = []
        for year, table in place_tables.items():
            parts.append(
                table.select(
                    "year",
                    "fips",
                    "state",
                    "county",
                    pl.col("cases").cast(pl.Int64),
                    pl.col("cases_outbreak").cast(pl.Int64),
                    *COVARIATES,
                    pl.col(model_score(statistical)).alias(STATISTICAL_SCORE),
                    pl.col(model_score(headline.mechanistic)).alias(
                        MECHANISTIC_SCORE
                    ),
                    pl.col(
                        score_column(condition, POPULATION_RANK_MODEL_NAME)
                    ).alias(POPULATION_SCORE),
                    pl.col(
                        score_column(condition, PRIOR_CASES_MODEL_NAME)
                    ).alias(PRIOR_CASES_SCORE),
                )
            )
        return pl.concat(parts)

    first_year = min(place_tables)
    return (
        discordance_places(frame(CONDITIONS[0]), first_year),
        concentration_places(
            frame(CONDITIONS[1], mean_cases=True), first_year
        ),
    )


def suffix_of(year):
    """The files of the cases: the holdout year is in the `_with_2026` ones."""
    return "_with_2026" if year >= HOLDOUT_YEAR else ""


def order_tasks(tasks):
    """The tasks of every part of every model and condition, in the order the
    results are wanted: the equal-weight scores of the first (the headline
    statistical) model with all cases, then the cases captured of every model,
    then the rest."""
    first = tasks[0][0]
    jobs = [
        (part,) + task
        for task in tasks
        for part in PARTS
        if part != "captured" or task[1] == CONDITIONS[0]
    ]

    def priority(job):
        part, model, condition = job[:3]
        if part == "mean" and model == first and condition == CONDITIONS[0]:
            return 0
        if part == "captured":
            return 1
        return 2 if condition == CONDITIONS[0] else 3

    return sorted(jobs, key=priority)  # a stable sort


WINDOW_FILE = "table_supplemental_window_2022_2026_validation.csv"
CAPTURED_FILE = "table_supplemental_cases_captured_2022_2026.csv"


def write_tables(window_rows, captured, output_dir):
    """Write the two tables of what is done so far (a reset of the machine loses
    only the task running)."""
    tables = (
        (WINDOW_FILE, window_rows),
        (CAPTURED_FILE, captured),
    )
    for name, rows in tables:
        if rows:
            rows_frame(rows).with_columns(
                pl.col(pl.Float64).round(4)
            ).write_csv(os.path.join(output_dir, name))


def run_tasks(jobs, output_dir=None, workers=WORKERS):
    """The rows of the two output tables, one task at a time as the pool of
    processes finishes them (spawn: JAX is multithreaded and must not be forked).
    With `output_dir` the tables are written after every task."""
    window_rows, captured = {}, []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for part, model, condition, result in pool.map(window_task, jobs):
            if part == "captured":
                captured += captured_rows(model, result)
            else:
                window_rows.setdefault((model, condition), {}).update(result)
            print(f"done: {part}, {model}, {condition}", flush=True)
            if output_dir is not None:
                write_tables(
                    [
                        row
                        for (m, c), rows in window_rows.items()
                        for row in wide_rows(m, c, rows)
                    ],
                    captured,
                    output_dir,
                )
    window_rows = [
        row
        for (m, c), rows in window_rows.items()
        for row in wide_rows(m, c, rows)
    ]
    return (
        rows_frame(window_rows).with_columns(pl.col(pl.Float64).round(4)),
        rows_frame(captured).with_columns(pl.col(pl.Float64).round(4)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replicates",
        type=int,
        default=1000,
        help="bootstrap replicates of the intervals (fewer for a quick look)",
    )
    parser.add_argument(
        "--output-dir",
        default="figures",
        help="the folder of the two tables",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=WORKERS,
        help="processes of the bootstrap (1 to use one core)",
    )
    args = parser.parse_args()

    tasks, yearly, place_tables = build_tasks(YEARS, WINDOWS, args.replicates)
    # what the discordance figure reads, before the bootstrap
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    places, concentration = discordance_inputs(place_tables, headline)
    places.write_csv(os.path.join(output_dir, PLACES_FILE_NAME))
    concentration.write_csv(os.path.join(output_dir, CONCENTRATION_FILE_NAME))
    curves_path = os.path.join(args.output_dir, CURVES_FILE)
    captured_curves(tasks).write_csv(curves_path)
    print(
        f"wrote {PLACES_FILE_NAME} ({places.height} places with {LEVEL}+ cases), "
        f"{CONCENTRATION_FILE_NAME} ({concentration.height} places with a case) "
        f"and {curves_path}"
    )
    window_table, captured_table = run_tasks(
        order_tasks(tasks), args.output_dir, args.workers
    )
    # the means of the table are those of the yearly scores
    checked, worst = check_means(
        window_table.filter(
            pl.col("window_definition").str.starts_with("equal-weight")
        )
        .rename({"window": "Evaluation year"})
        .drop("window_definition"),
        yearly,
        WINDOWS,
    )
    print(
        f"the means equal the yearly scores ({checked} values, largest difference {worst:.5f})"
    )
    window_path = os.path.join(args.output_dir, WINDOW_FILE)
    captured_path = os.path.join(args.output_dir, CAPTURED_FILE)
    window_table.write_csv(window_path)
    captured_table.write_csv(captured_path)
    print(f"wrote {window_path} and {captured_path}")
