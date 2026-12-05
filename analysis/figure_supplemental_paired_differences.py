"""
Supplemental figure: how much more each strategy of the nonmedical policy figure
averts than its benchmark, "counties with cases" (the counties with the most cases that
reach the same budget), at the same intensity, in both designs of the figure (the same residents,
and the same number of counties).

For each posterior draw the difference is the strategy's cases averted (% of the
baseline's cases of 2027-2030) minus the benchmark's, both from the same draw, so the
uncertainty they share cancels. Each violin is the differences inside their 95%
interval; the dot is the median and the bar the middle 50%. Violins are in the
colours of panel c of the nonmedical figure. Needs the draws of script 11 and the
files of script 10.

uv run analysis/figure_supplemental_paired_differences.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from figure_nonmedical_exemption_policy_interventions import (
    CAMPAIGN_POINTS,
    FUTURE_YEARS,
    HATCH_LINEWIDTH,
    INTENSITY_TEXT,
    MAIN_ORDER,
    MAIN_RESIDENTS_GROUP,
    STRATEGY_LABELS,
    Context,
    data_dir,
    group_title,
    has_uniform,
    is_uniform,
    output_dir,
    panel_figure,
    params,
    places_group,
    ranked_as,
    reach_text,
    read_strategy_inputs,
    scenario_tables,
    strategy_draws,
)

from outbreak_size.console import report_table
from outbreak_size.future_seeding import (
    baseline_risk_by_year,
    load_future_seeding,
)

BENCHMARK = "counties_with_cases"
FIG_DIR = "figures"
SCENARIO = "baseline"

if __name__ == "__main__":
    plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    seeding = load_future_seeding(
        output_dir,
        data_dir,
        params["future_seeding"],
        params["seed"],
        baseline_risk_by_year(
            output_dir, params["validation_globals_prior_sd"]
        ),
    )
    fips = seeding.fips
    inputs = read_strategy_inputs(output_dir, fips)
    ctx = Context(
        output_dir,
        fips,
        scenario_tables.importation_for_year(seeding, None),
        inputs,
    )
    main_group = MAIN_RESIDENTS_GROUP

    # the differences: the strategy's cases averted minus the benchmark's, per
    # draw, in each design (the same residents, the same number of counties)
    panels, rows = [], []
    for group in (main_group, places_group(inputs)):
        order = [
            s
            for s in MAIN_ORDER
            if s != BENCHMARK and (has_uniform(group) or not is_uniform(s))
        ]
        groups = []
        for points in CAMPAIGN_POINTS:
            draws = {
                s: strategy_draws(
                    ctx,
                    ranked_as(s, group),
                    points,
                    group,
                    SCENARIO,
                    FUTURE_YEARS,
                )
                for s in [BENCHMARK, *order]
            }
            differences = {s: draws[s] - draws[BENCHMARK] for s in order}
            groups.append((INTENSITY_TEXT[points], differences))
            for s, d in differences.items():
                p025, p25, median, p75, p975 = np.percentile(
                    d, [2.5, 25, 50, 75, 97.5]
                )
                rows.append(
                    {
                        "design": "same number of counties"
                        if group.startswith("places_")
                        else "same residents",
                        "strategy": STRATEGY_LABELS[s],
                        "intensity": INTENSITY_TEXT[points],
                        "median": median,
                        "p025": p025,
                        "p25": p25,
                        "p75": p75,
                        "p975": p975,
                        "share_of_draws_strategy_better": float(
                            (d > 0).mean()
                        ),
                    }
                )
            ctx.cache.clear()
        panels.append(
            dict(
                groups=groups,
                zero_line=True,
                order=order,
                title=group_title(ctx, group),
                reach=reach_text(ctx, group, order),
                ylabel="Cases averted beyond counties\nwith previous outbreaks (pp)",
            )
        )
    table = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4))
    path = os.path.join(FIG_DIR, "table_supplemental_paired_differences.csv")
    table.write_csv(path)
    report_table(
        table,
        path,
        "Cases averted by each strategy beyond the counties with previous outbreaks, at the same intensity",
        "One row per design, strategy and intensity: the strategy's cases averted minus the benchmark's, in percentage points of "
        "the baseline's cases of 2027-2030, per posterior draw (both from the same draw). The reference is the counties with previous "
        "outbreaks: those with at least 8 cases in a year (same residents) or the 10% of counties with the most cases in a year "
        "(same number of counties).",
        {
            "median": "median difference over the draws",
            "p025": "2.5th percentile (the violin starts here)",
            "p25": "25th percentile (the bar starts here)",
            "p75": "75th percentile (the bar ends here)",
            "p975": "97.5th percentile (the violin ends here)",
            "share_of_draws_strategy_better": "share of the draws in which the strategy averts more",
        },
    )
    panel_figure(
        panels, os.path.join(FIG_DIR, "figure_supplemental_paired_differences")
    )
