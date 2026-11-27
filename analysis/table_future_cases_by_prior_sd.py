"""
The cases projected for 2027-2030 under each vaccination scenario, for each
globals prior sd of `prior_sd_comparison` (params.yml): the national total of
each year and the cumulative total over the years, as the mean, the median and
the 95% interval of the draws (the imports of the counties included).

The cumulative total is the sum over the years of each draw, whose percentiles
are then taken; it is never the sum of the percentiles of the years.

Needs: script 08 (the importation samples) and script 07 run once for each sd
(uv run analysis/07_risk_projections.py, then --sd N for the other sds; each
run writes the draws of every scenario and year with its sd in their names).
Writes figures/table_future_cases_by_prior_sd.csv (or the file of --out).
"""

import argparse
import os

from numpyro import enable_x64

enable_x64()

import numpy as np
import polars as pl
import yaml

from outbreak_size.future_cases import (
    cumulative_total_draws,
    national_total_draws,
)
from outbreak_size.future_seeding import load_future_seeding
from outbreak_size.samples_io import load_samples
from outbreak_size.scenario_tables import cases_with_importations, draw_summary
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)
figures_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "figures"
)

PRIOR_SDS = params["prior_sd_comparison"]
# the outbreak years projected by script 07
YEARS = list(range(2027, 2031))
CUMULATIVE_LABEL = f"{YEARS[0]}-{YEARS[-1]} cumulative"


def projection_file(scenario, year, sd):
    return os.path.join(
        output_dir,
        f"risk_projections_{scenario}_{year}_globals_prior_sd={sd}.npz",
    )


def load_future_imports():
    """The seeding of the years projected (outbreak_size.future_seeding): the
    probability that each county is seeded and its expected imports of a year,
    from the places with cases per import and the imports of 2025 with their
    spread (the same draws for every scenario and sd)."""
    return load_future_seeding(
        output_dir,
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),
        params["future_seeding"],
        params["seed"],
    )


def summary_row(scenario, sd, years, total_draws):
    mean, median, p025, p975 = draw_summary(total_draws)
    return {
        "Vaccination scenario": VACCINATION_SCENARIO_LABELS[scenario],
        "Scenario key": scenario,
        "Globals prior sd": sd,
        "Years": years,
        "Mean cases": float(mean),
        "Median cases": float(median),
        "2.5th percentile": float(p025),
        "97.5th percentile": float(p975),
    }


def future_case_table():
    missing = [
        projection_file(scenario, year, sd)
        for sd in PRIOR_SDS
        for scenario in VACCINATION_SCENARIO_LABELS
        for year in YEARS
        if not os.path.exists(projection_file(scenario, year, sd))
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files of the projections are missing, run "
            "script 07 for each sd of prior_sd_comparison, for example: "
            + ", ".join(missing[:3])
        )
    seeding = load_future_imports()
    fips = seeding.fips
    rows = []
    for scenario in VACCINATION_SCENARIO_LABELS:
        for sd in PRIOR_SDS:
            totals = []
            for year in YEARS:
                probability, counts = seeding(year)
                draws = np.asarray(
                    load_samples(projection_file(scenario, year, sd))
                )
                assert draws.shape == probability.shape, (
                    scenario,
                    year,
                    sd,
                    draws.shape,
                    probability.shape,
                )
                assert draws.shape[1] == len(fips), (scenario, year, sd)
                totals.append(
                    national_total_draws(
                        cases_with_importations(draws, probability, counts)
                    )
                )
                rows.append(summary_row(scenario, sd, str(year), totals[-1]))
            rows.append(
                summary_row(
                    scenario,
                    sd,
                    CUMULATIVE_LABEL,
                    cumulative_total_draws(totals),
                )
            )
    return pl.from_dicts(rows)


def print_cumulative(table):
    cumulative = table.filter(pl.col("Years") == CUMULATIVE_LABEL)
    print(f"Cases {CUMULATIVE_LABEL}: mean [95% interval] for each sd")
    for scenario in VACCINATION_SCENARIO_LABELS:
        parts = []
        means = []
        for sd in PRIOR_SDS:
            row = cumulative.filter(
                (pl.col("Scenario key") == scenario)
                & (pl.col("Globals prior sd") == sd)
            ).row(0, named=True)
            means.append(row["Mean cases"])
            parts.append(
                f"sd {sd}: {row['Mean cases']:,.0f} "
                f"[{row['2.5th percentile']:,.0f}, "
                f"{row['97.5th percentile']:,.0f}]"
            )
        ratio = (
            f"   ratio of means, sd {PRIOR_SDS[1]} / sd {PRIOR_SDS[0]}: "
            f"{means[1] / means[0]:.2f}"
            if len(PRIOR_SDS) == 2
            else ""
        )
        print(f"  {scenario:22s} " + "   ".join(parts) + ratio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=os.path.join(
            figures_dir, "table_future_cases_by_prior_sd.csv"
        ),
        help="The csv to write (default: figures/table_future_cases_by_"
        "prior_sd.csv).",
    )
    args = parser.parse_args()
    table = future_case_table()
    table.write_csv(args.out)
    print(f"Wrote {args.out} ({table.height} rows)")
    print_cumulative(table)
