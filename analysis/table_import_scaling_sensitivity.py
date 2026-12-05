"""
Sensitivity of the projected cases to rising international imports: the national cases of each year 2027-2030, and their sum over the
four years, in every vaccination scenario, when the imports are as in the
projections (the level of 2025 every year) and when they rise in a straight
line to twice that level in 2030 (outbreak_size.import_scaling.IMPORT_RAMP:
x1.25, x1.5, x1.75, x2 in 2027-2030), and when they fall back to the average of
2022-2024 in every year (2025 was a year of unusually high imports: the imports of a
year are multiplied by the ratio of those national imports to the imports of 2025,
the level of the projections).

The draws are those of script 07 (risk_projections_<scenario>_<year>_...npz) and
the seeding is that of the projection figures (outbreak_size.future_seeding): the
imports of a year are multiplied, the places seeded (places per import times the
imports) and the expected imports follow, and the probability that a county is
seeded is recomputed, not scaled. The cases of a year in a posterior draw are
the outbreak size of each county times its probability of being seeded plus its
expected imports, added over the counties; the cumulative cases of a draw are the
sum of its yearly cases. Each cell is the median and the 95% interval over the
draws.

Run after script 07 (the draws of all six scenarios). Writes
figures/table_supplemental_import_doubling_sensitivity.csv: the yearly and the
cumulative cases only, as text ready to paste into a document.

    uv run analysis/table_import_scaling_sensitivity.py
"""

import os
import pickle

import numpy as np
import polars as pl
import yaml

from outbreak_size.console import report_table
from outbreak_size.future_cases import cumulative_total_draws
from outbreak_size.future_seeding import (
    baseline_risk_by_year,
    make_future_seeding,
    places_per_import_series,
)
from outbreak_size.import_scaling import (
    IMPORT_RAMP,
    YEARS,
    interval_text,
    national_cases_by_year,
)
from outbreak_size.importation import future_importation_draws
from outbreak_size.samples_io import LazyDraws
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS

data_dir = "data"
output_dir = "outputs"
fig_dir = "figures"
OUTPUT_FILE = os.path.join(
    fig_dir, "table_supplemental_import_doubling_sensitivity.csv"
)

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)
GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]
IMPORT_LEVELS = {
    "Unchanged": None,
    "Rising to 2x by 2030": IMPORT_RAMP,
}
# the levels that fall back to earlier years are added in the main program (they need the imports of the years)
FALLBACK_LEVELS = {
    "Falling back to the 2022-2024 average": (2022, 2023, 2024),
}


if __name__ == "__main__":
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
    future_base = pl.read_csv(
        os.path.join(output_dir, "projection_dataset_baseline_2027.csv"),
        schema_overrides={"fips": pl.String},
    )
    probability, counts = future_importation_draws(import_df, future_base)
    # the imports of the years (script 08's state-level totals, as in the seeding): the factors of the fall-back levels
    _, imports_by_year = places_per_import_series(
        data_dir,
        tuple(range(2011, max(params["future_seeding"]["rho_fit_years"]) + 1)),
    )
    imports_now = imports_by_year[params["future_seeding"]["imports_year"]]
    for level, years_back in FALLBACK_LEVELS.items():
        factor = (
            float(np.mean([imports_by_year[y] for y in years_back]))
            / imports_now
        )
        IMPORT_LEVELS[level] = {year: factor for year in YEARS}
        print(
            f"{level}: imports {np.mean([imports_by_year[y] for y in years_back]):.1f} against {imports_now} in {params['future_seeding']['imports_year']}: factor {factor:.3f}"
        )
    risk = baseline_risk_by_year(output_dir, GLOBALS_PRIOR_SD)
    seedings = {
        level: make_future_seeding(
            probability,
            counts,
            data_dir,
            params["future_seeding"],
            params["seed"],
            imports_multiplier=ramp,
            risk_by_year=risk,
        )
        for level, ramp in IMPORT_LEVELS.items()
    }
    unchanged, rising = seedings["Unchanged"], seedings["Rising to 2x by 2030"]
    # the check that the rising imports are the unchanged ones times the ramp
    # (same draws of the yearly levels), and what the seeding does
    for year in YEARS:
        assert np.allclose(
            rising(year)[1], IMPORT_RAMP[year] * unchanged(year)[1]
        )
        print(f"unchanged  {unchanged.describe(year)}")
        print(f"rising     {rising.describe(year)}")
        for level in FALLBACK_LEVELS:
            assert np.allclose(
                seedings[level](year)[1],
                IMPORT_LEVELS[level][year] * unchanged(year)[1],
            )
            print(f"{level[:22]:22s} {seedings[level].describe(year)}")

    draws = LazyDraws(
        {
            (scenario, year): os.path.join(
                output_dir,
                f"risk_projections_{scenario}_{year}_globals_prior_sd={GLOBALS_PRIOR_SD}.npz",
            )
            for scenario in VACCINATION_SCENARIO_LABELS
            for year in YEARS
        },
        n_columns=future_base.height,
    )

    # the years in the outer loop: the seeding keeps the draws of the last year
    # it was asked for, so every scenario of a year reuses them
    cases = {
        (scenario, level): {}
        for scenario in VACCINATION_SCENARIO_LABELS
        for level in IMPORT_LEVELS
    }
    for year in YEARS:
        for scenario in VACCINATION_SCENARIO_LABELS:
            size = draws[(scenario, year)]
            for level, seeding in seedings.items():
                cases[(scenario, level)].update(
                    national_cases_by_year(
                        lambda _year: size, seeding, years=(year,)
                    )
                )
    rows = []
    for scenario, label in VACCINATION_SCENARIO_LABELS.items():
        for level in IMPORT_LEVELS:
            by_year = cases[(scenario, level)]
            rows.append(
                {
                    "Vaccination scenario": label,
                    "Importations": level,
                    **{
                        str(year): interval_text(by_year[year])
                        for year in YEARS
                    },
                    f"Cumulative {YEARS[0]}–{YEARS[-1]}": interval_text(
                        cumulative_total_draws([by_year[y] for y in YEARS])
                    ),
                }
            )
    table = pl.from_dicts(rows)
    table.write_csv(OUTPUT_FILE)
    report_table(
        table,
        OUTPUT_FILE,
        "Projected US measles cases 2027-2030 under different levels of international importations",
        "National cases of each year and cumulative 2027-2030, in every vaccination scenario, when importations stay at their 2025 level, rise "
        "linearly to twice that level by 2030, or fall back to their 2022-2024 average. Each cell is the median (2.5th to 97.5th percentile) "
        "over the posterior draws.",
        {
            "Importations": "the importation level (Unchanged = the 2025 level of the projections)",
            "2027 ... 2030": "national cases of that year",
            "Cumulative 2027-2030": "national cases summed over the four years in each draw, then summarized",
        },
    )
