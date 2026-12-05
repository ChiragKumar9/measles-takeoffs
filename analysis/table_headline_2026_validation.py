"""
The headline models on 2026: a prospective validation of the model of script 07
(the headline statistical model, chosen with 06b_choose_headline_models.py),
trained on its own window (from its start year to 2025) by `06_rolling_validation.py
--headline-2026`, and of the headline mechanistic model of its window.

The model is scored as in table_model_performance_validation.py (the same
places, the same imports drawn for the places, the same scores), against the
cases of 2026 (to September/October: a part year), next to the comparators
that need no model fit of 2026: the headline mechanistic model, the rankings by
coverage, population and prior cases, and the import model alone.
There is no gap from the best of a pool (a pool has one model here), and the
scores of 2026 are not part of S1 or S2, which stay on 2021-2025. Every score
has the lower and upper end of a 95% interval from the bootstrap of the places
that S1 uses (by cluster, a state joined to the states of an outbreak that
crosses its border, each score on its own split of the places with its level of
cases or more against the others; outbreak_size.summary_scores): it counts the
sampling of the places of
the year, as one year has no other year to vary (`--replicates` for fewer than
1000, for a quick look).

The table is written to figures/table_supplemental_headline_2026_validation.csv,
for all the places.

Run after 06b_choose_headline_models.py, 06_rolling_validation.py
--headline-2026 and after 00, 01 (the cases of 2026 are in their _with_2026
files), 05 and 08.
"""

import argparse
import gc
import os
import pickle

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
    flagged_counts,
    subset_score,
)
from outbreak_size.event_scores import (
    import_count_moments,
    mechanistic_event_scores,
    mechanistic_outbreak_event_scores,
    statistical_event_scores,
)
from outbreak_size.flag_discordance import COVARIATES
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
from outbreak_size.model_inputs import COVARIATE_SCALES
from outbreak_size.model_selection import (
    COVERAGE_RANK_MODEL_NAME,
    IMPORT_MODEL_NAME,
    POPULATION_RANK_MODEL_NAME,
    PRIOR_CASES_MODEL_NAME,
)
from outbreak_size.outbreak_clusters import place_file_clusters
from outbreak_size.place_scores import place_score_table, place_value_table
from outbreak_size.poisson import LIKELIHOODS
from outbreak_size.prior_cases import place_key, prior_cases_score
from outbreak_size.samples_io import load_samples
from outbreak_size.summary_scores import (
    check_means,
    single_year_summary,
    window_column,
)
from outbreak_size.validation import (
    keep_rows,
    validation_file_name,
    variant_file_suffix,
)
from outbreak_size.year_rows import validation_year_rows

data_dir = "data"
output_dir = "outputs"
fig_dir = "figures"

YEAR = 2026

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--likelihood",
        choices=LIKELIHOODS,
        default=params["validation_likelihood"],
    )
    parser.add_argument(
        "--covariate-scale",
        choices=COVARIATE_SCALES,
        default=params["covariate_scale"],
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=1000,
        help="bootstrap replicates of the intervals (fewer for a quick look)",
    )
    parser.add_argument(
        "--bootstrap-models",
        nargs="+",
        default=None,
        help="the models that get an interval of the bootstrap; the other "
        "models have their scores and no interval (NaN)",
    )
    args = parser.parse_args()
    VARIANT_SUFFIX = variant_file_suffix(args.likelihood, args.covariate_scale)

    # the headline models, as 06b_choose_headline_models.py selected them,
    # and the years each is trained on before 2026
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    design = headline.statistical
    years = training_years(design.start_year, YEAR)
    assert years[-1] == YEAR - 1
    print(f"Headline model: {design.name}, trained on {years[0]}-{years[-1]}")
    model_name = statistical_model_name(
        design.covariates, design.spatial, design.pooled, design.start_year
    )
    mechanistic_years = training_years(headline.mechanistic_start_year, YEAR)
    assert mechanistic_years[-1] == YEAR - 1
    print(
        f"Headline mechanistic model: {headline.mechanistic}, trained on "
        f"{mechanistic_years[0]}-{mechanistic_years[-1]}"
    )

    # the observed cases: the cases of 2011-2026 and the counties without
    # vaccine data (2021 on), keyed like the places of the validation year
    analysis = pl.read_csv(
        os.path.join(data_dir, "analysis_dataset_with_2026.csv"),
        schema_overrides={"fips": pl.String},
    )
    missing_all = pl.read_csv(
        os.path.join(data_dir, "missing_counties_with_2026.csv"),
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
    import_df = import_df.with_columns(
        importation_probability_samples=pl.Series(probability_samples),
        expected_importations_samples=pl.Series(count_samples),
    )

    # the places of 2026
    places, keep = validation_year_rows(
        YEAR, output_dir, import_df, analysis, list(COVARIATES)
    )
    observed_in_rows = int(places["cases"].sum())
    observed_in_files = int(
        analysis.filter(pl.col("year") == YEAR)["cases"].sum()
    )
    print(
        f"{YEAR}: {places.height} places; cases of the places {observed_in_rows}, "
        f"cases of the files {observed_in_files}"
    )
    if observed_in_rows != observed_in_files:
        print(
            "WARNING: cases of the files that are on no place of the "
            f"validation rows: {observed_in_files - observed_in_rows}"
        )

    true = np.array([int(t) for t in places["cases"].to_numpy()])
    true_outbreak = np.array(
        [int(t) for t in places["cases_outbreak"].to_numpy()]
    )
    introduced = true >= 1
    # the "any window" outcomes of one year are the year's own: a place that
    # had this many cases in the year
    window_all = {level: true >= level for level in (1, 5, 10, 20)}

    # --- the draws of the headline model and the comparators ---
    samples = keep_rows(
        load_samples(
            os.path.join(
                output_dir,
                validation_file_name(
                    years,
                    design.pooled,
                    design.spatial,
                    design.covariates + VARIANT_SUFFIX,
                    GLOBALS_PRIOR_SD,
                ),
            )
        ),
        keep,
        "2026 fold draws",
    )
    # the seeding of 2026 (outbreak_size.future_seeding): the imports and the
    # places with cases per import of the year, the places beyond the imports
    # placed by the local risk of the model (the outbreak size it predicts for
    # the place), as the national totals of 2026 are seeded; the importation
    # draws of the places are those of script 08
    raw_expected_imports = np.vstack(
        list(places["expected_importations_samples"].to_numpy())
    ).T
    raw_probability = np.vstack(
        list(places["importation_probability_samples"].to_numpy())
    ).T

    def seed_2026(mean_outbreak_size):
        """(probability that each place is seeded, expected imports,
        seeded, imports) of 2026 for a model with this expected outbreak
        size per place: the world is drawn from the seed and the year (the
        imports are the same for every model)."""
        probability, expected_imports = county_scoring_seeding(
            YEAR,
            raw_probability,
            raw_expected_imports,
            data_dir,
            params["future_seeding"],
            params["seed"],
            risk=mean_outbreak_size,
        )
        seeded, imports = county_worlds(
            probability, expected_imports, params["seed"], YEAR
        )
        return probability, expected_imports, seeded, imports

    # the draws of all the cases of the places in the simulated worlds, the
    # risk score and the forecast of the cases including imports are the
    # expected cases, not the mean of the simulated cases
    mean_statistical = np.asarray(jnp.mean(samples, axis=0))
    probability, expected_imports, seeded, imports = seed_2026(
        mean_statistical
    )
    draws_all = world_cases(samples, seeded, imports)[1]
    expected_cases = expected_case_draws(
        samples, probability, expected_imports
    ).mean(axis=0)
    # the levels of 5+ cases and more are ranked by the probability of the
    # level (outbreak_size.event_scores)
    cases_score, outbreak_score = statistical_event_scores(
        samples,
        probability,
        expected_imports,
        expected_cases,
        mean_statistical,
    )

    mechanistic_file = load_samples(
        os.path.join(
            output_dir,
            f"predictive_final_outbreak_size_predictions_{mechanistic_years}.npz",
        )
    )
    mechanistic_samples = keep_rows(
        mechanistic_file["cases"], keep, "mechanistic draws"
    )
    mechanistic_mean = keep_rows(
        mechanistic_file["mean"], keep, "mechanistic mean"
    )[0]
    mechanistic_coverage = keep_rows(
        mechanistic_file["coverage"], keep, "mechanistic coverage"
    )[0]
    mechanistic_score = mechanistic_outbreak_event_scores(
        np.asarray(mechanistic_mean, dtype=float),
        np.asarray(mechanistic_coverage, dtype=float),
    )
    mean_2026 = np.asarray(mechanistic_mean, dtype=float)
    (
        mechanistic_probability,
        mechanistic_imports_expected,
        mechanistic_seeded,
        mechanistic_imports,
    ) = seed_2026(mean_2026)
    mechanistic_draws_all = world_cases(
        mechanistic_samples, mechanistic_seeded, mechanistic_imports
    )[1]
    mechanistic_expected_cases = expected_case_draws(
        mechanistic_samples,
        mechanistic_probability,
        mechanistic_imports_expected,
    ).mean(axis=0)
    mechanistic_cases_score = mechanistic_event_scores(
        mean_2026,
        import_count_moments(
            mechanistic_probability, mechanistic_imports_expected
        ),
        mechanistic_expected_cases,
    )
    prior_cases = prior_cases_score(
        case_history,
        places.select(
            place_key(pl.col("fips"), pl.col("state"), pl.col("county")).alias(
                "place"
            )
        )["place"],
        YEAR,
    )
    coverage_score = -np.asarray(mechanistic_coverage, dtype=float)
    population_score = places["pop"].to_numpy().astype(float)
    # the expected imports are the same for every model of the seeding
    import_score = np.asarray(expected_imports, dtype=float).mean(axis=0)
    gc.collect()

    flagged = {}  # the places each model flags in the year (flagged_counts), set by score

    def score(place_mask):
        """The table of the models on the places of `place_mask`."""
        scores = ScoreBook()
        # the scores of every place, for the intervals of the table
        place_scores = {}
        mask_introduced = introduced[place_mask]

        def add(
            name,
            score_all,
            score_outbreak,
            draws_all=None,
            draws_outbreak=None,
            forecast_all=None,
        ):
            score_all = subset_score(score_all, place_mask)
            score_outbreak = subset_score(score_outbreak, place_mask)
            place_scores[(name, YEAR)] = (
                copy_score(score_all),
                copy_score(score_outbreak),
            )
            scores.add(
                name,
                YEAR,
                true[place_mask],
                true_outbreak[place_mask][mask_introduced],
                score_all,
                subset_score(score_outbreak, mask_introduced),
                None
                if draws_all is None
                else np.asarray(draws_all)[:, place_mask],
                None
                if draws_outbreak is None
                else np.asarray(draws_outbreak)[:, place_mask][
                    :, mask_introduced
                ],
                windows_all={k: v[place_mask] for k, v in window_all.items()},
                forecast_all=None
                if forecast_all is None
                else np.asarray(forecast_all)[place_mask],
            )

        add(
            model_name,
            cases_score,
            outbreak_score,
            draws_all,
            samples,
            forecast_all=expected_cases,
        )
        add(
            headline.mechanistic,
            mechanistic_cases_score,
            mechanistic_score,
            mechanistic_draws_all,
            mechanistic_samples,
            forecast_all=mechanistic_expected_cases,
        )
        for rank_name, rank_score in (
            (COVERAGE_RANK_MODEL_NAME, coverage_score),
            (POPULATION_RANK_MODEL_NAME, population_score),
            (PRIOR_CASES_MODEL_NAME, prior_cases),
        ):
            add(rank_name, rank_score, rank_score)
        add(
            IMPORT_MODEL_NAME,
            import_score,
            import_score,
            draws_all=imports,
            forecast_all=import_score,
        )
        # the row of the average over the years is the year itself here
        yearly = scores.table().filter(
            pl.col("Evaluation year").cast(pl.String) != "2021-2025"
        )
        flagged["table"] = flagged_counts(yearly)
        # the scores of the year with the interval of the bootstrap of the
        # places, as S1 has it for 2021-2025 (summary_scores)
        window_columns = [window_column(level) for level in window_all]
        kept = places.filter(pl.Series(place_mask)).with_columns(
            [
                pl.Series(window_column(level), v[place_mask])
                for level, v in window_all.items()
            ]
        )
        # the cluster of each place for the bootstrap: its state, joined to the
        # states of an outbreak that crosses a border
        adjacency_data = pl.read_csv(
            os.path.join(data_dir, "county_adjacencies.txt"),
            separator="|",
            schema_overrides={
                "County GEOID": pl.String,
                "Neighbor GEOID": pl.String,
            },
        )
        kept = kept.with_columns(
            pl.Series("cluster", place_file_clusters(kept, adjacency_data))
        )
        place_table = place_score_table(
            {YEAR: kept},
            place_scores,
            CONDITIONS,
            [*COVARIATES, *window_columns, "cluster"],
        )
        value_table = place_value_table(
            scores.place_values, {YEAR: mask_introduced}, CONDITIONS
        )
        table = single_year_summary(
            YEAR,
            place_table,
            value_table,
            args.replicates,
            params["seed"],
            args.bootstrap_models,
        ).with_columns(pl.col(pl.Float64).round(4))
        # the means of the summary are the scores of the year itself
        checked, worst = check_means(table, yearly, {str(YEAR): [YEAR]})
        print(
            f"the means equal the scores of the year ({checked} values "
            f"checked, largest difference {worst:.5f})"
        )
        return table

    everywhere = np.ones(places.height, dtype=bool)
    table_all = score(everywhere)
    print(f"\nScores on all {places.height} places of {YEAR}:")

    def means(table):
        return table.select(
            c for c in table.columns if not c.endswith((", lower", ", upper"))
        )

    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print(means(table_all))

    out_path = os.path.join(
        fig_dir, "table_supplemental_headline_2026_validation.csv"
    )
    table_all.write_csv(out_path)
    print(f"\nSaved {out_path}")
    # the places each model flags in 2026 (a tie across the cutoff is left out)
    flagged_path = os.path.join(
        fig_dir, "table_supplemental_places_flagged_2026.csv"
    )
    flagged["table"].write_csv(flagged_path)
    print(f"Saved {flagged_path}")
