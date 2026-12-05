"""
The zero-change placebo (Reviewer 2, Comment 6): every county is "treated" with a change of 0 (script 10 writes it as the intervention
`placebo_zero`; script 11 runs the model on it in every vaccination scenario and year, with the same posterior draws and random key as the
run without an intervention). The change of the cases of every county, posterior draw and year must be exactly 0, and so must the
cases averted that every strategy composition would give for it. The table gives, for every vaccination scenario and year (and the sum of
the years), the largest absolute difference between the predicted cases of the placebo and of no intervention over all draws and counties,
and the national cases averted (median and 95% interval over the draws), for the sampled draws and for the expected cases.

Run after scripts 10 and 11. Writes figures/table_supplemental_zero_change_placebo.csv.

    uv run analysis/table_zero_change_placebo.py

To check only some scenarios (for example while step 11 is still running), give their names; the table then goes to
figures/table_supplemental_zero_change_placebo_<names>.csv and the full table is not touched:

    uv run analysis/table_zero_change_placebo.py baseline
"""

import os
import sys

import numpy as np
import polars as pl

from outbreak_size.console import report_table
from outbreak_size.interventions import PLACEBO, POLICY_SCENARIOS
from outbreak_size.samples_io import load_samples

output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)
fig_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")

SCENARIOS = list(POLICY_SCENARIOS)
YEARS = [2027, 2028, 2029, 2030]
ONLY = sys.argv[1:]  # scenario names given on the command line (default: all)
if ONLY:
    assert set(ONLY) <= set(SCENARIOS), ONLY
    SCENARIOS = ONLY


def load(kind, intervention, scenario, year):
    """The draws (draws x counties) and the fips of a run; kind is "risk_projections" (sampled) or "expected_projections"."""
    pkg = load_samples(
        os.path.join(
            output_dir, f"{kind}_{intervention}_{scenario}_{year}.npz"
        )
    )
    key = "predictions" if kind == "risk_projections" else "expected"
    return np.asarray(pkg[key], dtype=np.float64), list(pkg["fips"])


def interval(x):
    low, median, high = np.percentile(x, [2.5, 50, 97.5])
    return float(median), float(low), float(high)


if __name__ == "__main__":
    rows = []
    for kind, label in (
        ("risk_projections", "sampled outbreak sizes"),
        ("expected_projections", "expected outbreak sizes"),
    ):
        for scenario in SCENARIOS:
            total = 0.0
            largest = 0.0
            for year in YEARS:
                none, fips_none = load(kind, "no_intervention", scenario, year)
                placebo, fips_placebo = load(kind, PLACEBO, scenario, year)
                assert fips_none == fips_placebo
                averted = (none - placebo).sum(axis=1)  # per draw (cases)
                total = total + averted
                year_max = float(np.abs(none - placebo).max())
                largest = max(largest, year_max)
                median, low, high = interval(averted)
                rows.append(
                    dict(
                        outbreak_sizes=label,
                        vaccination_scenario=scenario,
                        year=str(year),
                        max_abs_difference_in_cases=year_max,
                        cases_averted_median=median,
                        cases_averted_p025=low,
                        cases_averted_p975=high,
                    )
                )
            median, low, high = interval(total)
            rows.append(
                dict(
                    outbreak_sizes=label,
                    vaccination_scenario=scenario,
                    year="2027-2030",
                    max_abs_difference_in_cases=largest,
                    cases_averted_median=median,
                    cases_averted_p025=low,
                    cases_averted_p975=high,
                )
            )
    table = pl.DataFrame(rows)
    suffix = "_" + "_".join(ONLY) if ONLY else ""
    table.write_csv(
        os.path.join(
            fig_dir, f"table_supplemental_zero_change_placebo{suffix}.csv"
        )
    )
    worst = table["max_abs_difference_in_cases"].max()
    report_table(
        table.filter(pl.col("year") == "2027-2030"),
        os.path.join(
            fig_dir, f"table_supplemental_zero_change_placebo{suffix}.csv"
        ),
        "Zero-change placebo: cases averted when every county is treated with a change of 0",
        "Every county is given an intervention that changes nothing; the predicted cases must be identical to the no-intervention "
        "cases, so the cases averted must be exactly 0. Printed here: the 2027-2030 row of every vaccination scenario and kind of "
        "outbreak size (the file also has each year).",
        {
            "max_abs_difference_in_cases": "largest absolute difference, over all counties, draws and years, between the cases with the placebo and without an intervention",
            "cases_averted_*": "national cases averted by the placebo: median and 2.5th/97.5th percentile over the draws",
        },
    )
    print(
        f"CHECK: largest absolute difference in the cases of any county, draw and year = {worst}  (must be exactly 0)"
    )
    assert worst == 0.0, "the zero-change placebo changed the cases"
