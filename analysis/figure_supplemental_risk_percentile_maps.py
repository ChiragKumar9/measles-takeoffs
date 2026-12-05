"""
Supplemental figure: four maps of the outbreak risk percentile of the counties,
in a 2x2 layout.

    top row     incidence: the percentile of the county's cases / population
    bottom row  count:     the percentile of the county's cases
    left column     2027, the first projected year
    right column    2027-2030, the cases of the four years added up

A county's percentile is that of its mean over the posterior draws (the
highest being the highest risk), the same ranking as panel e of
figure_validation_and_risk_projections.py (outbreak_size.ranking.risk_percentile)
and the same colours. The cases of a draw are the probability that the county is
seeded times the outbreak size (clipped at the population of the county) plus the
expected importations, both from the seeding of the year
(outbreak_size.future_seeding), the vaccination scenario being `baseline`
(vaccination trends continue).

2027 (the first projected year: the fit has seen the cases through 2026) is read
from outputs/assembled_projection_results.csv (script 09: the columns
unconditioned_count_rank and unconditioned_incidence_rank, those of panel e of
figure_validation_and_risk_projections.py). 2027-2030 is
built here from the draws of script 07 (risk_projections_baseline_<year>_*.npz):
every draw adds up the cases of the four years, with the seeding of each year
(as in the policy figure), and the counties are ranked on that sum.

Run after 07_risk_projections.py and 09_assemble_projection_results.py (and the
importation draws of 08). Writes figures/figure_supplemental_risk_percentile_maps.png
and .pdf, and figures/table_supplemental_risk_percentile_maps.csv (the four
percentiles of every county).
"""

from numpyro import enable_x64

enable_x64()

import importlib.util
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from outbreak_size.future_seeding import (
    baseline_risk_by_year,
    load_future_seeding,
)
from outbreak_size.ranking import risk_percentile
from outbreak_size.samples_io import LazyDraws
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS
from outbreak_size.validation import require_width

root = os.path.dirname(os.path.dirname(__file__))
output_dir = os.path.join(root, "outputs")
fig_dir = os.path.join(root, "figures")

# the map and the panel letters of the main validation and projections figure
# (importing it runs only its definitions)
spec = importlib.util.spec_from_file_location(
    "validation_figure",
    os.path.join(
        root, "analysis", "figure_validation_and_risk_projections.py"
    ),
)
validation_figure = importlib.util.module_from_spec(spec)  # type: ignore
spec.loader.exec_module(validation_figure)  # type: ignore

with open(os.path.join(root, "params.yml"), "r") as f:
    params = yaml.safe_load(f)

GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]
FUTURE_YEARS = [2027, 2028, 2029, 2030]
SCENARIO = "baseline"
# the year whose projection dataset gives the population of the counties
LOCATIONS_YEAR = 2027
RISK_LABEL = "Outbreak risk percentile"
# layout of the figure, in inches: the height of a row of maps, the space
# under it for the colour bar and its labels, the gap between map and bar
MAP_ROW_INCHES = 6.6
SPACER_INCHES = 2.4
COLORBAR_GAP_INCHES = 0.05


def future_cumulative_ranks(years, scenario, globals_prior_sd):
    """
    The risk percentile (0 to 100) of every county of the projections by its
    cases added up over `years`, as a count and as an incidence (cases / the
    population of the county): a frame with fips, state, county, pop and the
    columns cumulative_count_rank and cumulative_incidence_rank.

    Each draw is: for every year, min(outbreak size, population) times the
    probability that the county is seeded plus the expected importations (cases
    of the county, as in outbreak_size.results.county_results), both of the
    seeding of the year, summed over the years.
    """
    seeding = load_future_seeding(
        output_dir,
        os.path.join(root, "data"),
        params["future_seeding"],
        params["seed"],
        baseline_risk_by_year(output_dir, globals_prior_sd),
    )
    fips = seeding.fips
    locations = pl.read_csv(
        os.path.join(
            output_dir, f"projection_dataset_baseline_{LOCATIONS_YEAR}.csv"
        ),
        schema_overrides={"fips": pl.String},
    )
    if "in_train" in locations.columns:
        locations = locations.filter(pl.col("in_train") == 0)
    locations = locations.select("fips", "state", "county", "pop").unique(
        subset="fips", maintain_order=True
    )
    # the draws are matched to the counties by position: put the locations in
    # the order of the importation draws, and stop if a county is missing
    ordered = pl.DataFrame({"fips": fips}).join(
        locations, on="fips", how="left", maintain_order="left"
    )
    assert ordered["pop"].null_count() == 0, "a county has no population"
    pop = ordered["pop"].to_numpy().astype(np.float64).reshape(1, -1)
    # the draws of every scenario of script 07 as it saved them
    scenario_draws = LazyDraws(
        {
            (name, year): os.path.join(
                output_dir,
                f"risk_projections_{name}_{year}_globals_prior_sd={globals_prior_sd}.npz",
            )
            for name in VACCINATION_SCENARIO_LABELS
            for year in years
        },
        n_columns=len(fips),
    )

    cumulative = np.zeros((seeding.n_draws, len(fips)))
    for year in years:
        probability, counts = seeding(year)
        size = require_width(
            scenario_draws[(scenario, year)],
            len(fips),
            f"{scenario} {year} draws",
        )
        size = np.asarray(size, dtype=np.float64)
        assert size.shape == probability.shape, (
            f"{year}: {size.shape[0]} outbreak size draws, "
            f"{probability.shape[0]} importation draws"
        )
        cumulative += np.minimum(size, pop) * probability + counts
    return ordered.with_columns(
        cumulative_count_rank=pl.Series(risk_percentile(cumulative)),
        cumulative_incidence_rank=pl.Series(risk_percentile(cumulative / pop)),
    )


if __name__ == "__main__":
    first_year = pl.read_csv(
        os.path.join(output_dir, "assembled_projection_results.csv"),
        schema_overrides={"fips": pl.String},
    ).select(
        "fips",
        "unconditioned_count_rank",
        "unconditioned_incidence_rank",
    )
    future = future_cumulative_ranks(FUTURE_YEARS, SCENARIO, GLOBALS_PRIOR_SD)
    print(
        f"{FUTURE_YEARS[0]}: {first_year.height} counties; "
        f"{FUTURE_YEARS[0]}-{FUTURE_YEARS[-1]}: {future.height} counties"
    )

    # (row, column): the fips, the percentile, the panel title
    panels = {
        (0, 0): (
            first_year["fips"],
            first_year["unconditioned_incidence_rank"],
        ),
        (0, 1): (future["fips"], future["cumulative_incidence_rank"]),
        (1, 0): (first_year["fips"], first_year["unconditioned_count_rank"]),
        (1, 1): (future["fips"], future["cumulative_count_rank"]),
    }
    # layout (inches): two rows of maps with the colour bar under each, the
    # spacer between the rows holds the colour bar and its labels
    map_inches, spacer_inches = MAP_ROW_INCHES, SPACER_INCHES
    fig = plt.figure(figsize=(22, (2 * map_inches + spacer_inches) / 0.95))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[map_inches, spacer_inches, map_inches],
        hspace=0,
        wspace=0.04,
        left=0.03,
        right=0.99,
        top=0.99,
        bottom=0.04,
    )
    ax = np.array(
        [[fig.add_subplot(grid[row, col]) for col in (0, 1)] for row in (0, 2)]
    )
    colorbars = {}
    for (row, column), (fips, values) in panels.items():
        validation_figure.map_fips_code_data(
            fips,
            values,
            fig,
            ax[row, column],
            cbar_label=RISK_LABEL,
            cbar_type="percentile_risk",
            point_data=None,
        )
        colorbars[row, column] = fig.axes[-1]
    # each map fills its cell from the top, its colour bar sits right under it
    for row, column in colorbars:
        ax[row, column].set_position(grid[2 * row, column].get_position(fig))
        ax[row, column].set_anchor("N")
    fig.canvas.draw()
    for (row, column), colorbar_ax in colorbars.items():
        shown = ax[row, column].get_position()
        bar = colorbar_ax.get_position()
        gap = COLORBAR_GAP_INCHES / fig.get_size_inches()[1]
        colorbar_ax.set_position(
            [
                shown.x0 + (shown.width - bar.width) / 2,
                shown.y0 - bar.height - gap,
                bar.width,
                bar.height,
            ]
        )
    ax[0, 0].set_title(f"{FUTURE_YEARS[0]}", fontsize=36)
    ax[0, 1].set_title(
        f"Cumulative {FUTURE_YEARS[0]}–{FUTURE_YEARS[-1]}", fontsize=36
    )
    for row, label in enumerate(("Incidence", "Count")):
        ax[row, 0].text(
            -0.02,
            0.55,
            label,
            transform=ax[row, 0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=36,
        )
    for (row, column), letter in zip(panels, "abcd"):
        validation_figure.panel_letter(ax[row, column], letter)
    for ext in ["png", "pdf"]:
        fig.savefig(
            os.path.join(
                fig_dir, f"figure_supplemental_risk_percentile_maps.{ext}"
            ),
            dpi=300,
            bbox_inches="tight",
        )

    table = future.select(
        "fips",
        "state",
        "county",
        "pop",
        "cumulative_incidence_rank",
        "cumulative_count_rank",
    ).join(
        first_year.rename(
            {
                "unconditioned_incidence_rank": "incidence_rank_2027",
                "unconditioned_count_rank": "count_rank_2027",
            }
        ),
        on="fips",
        how="full",
        coalesce=True,
    )
    table.sort("fips").write_csv(
        os.path.join(fig_dir, "table_supplemental_risk_percentile_maps.csv")
    )
    print("wrote figures/figure_supplemental_risk_percentile_maps.{png,pdf}")
