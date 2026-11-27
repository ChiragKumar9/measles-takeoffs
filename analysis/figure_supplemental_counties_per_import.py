"""
Supplemental figure: the counties with cases per international import.

    a  the places (counties, and regions of several counties as one place) with
       cases and the international imports of each year, 2011-2025
    b  the places with cases per import in 2021-2025 (a dashed line at 1) and the
       straight line fitted to those years, extended to 2026
    c  one dot per state: the places with cases the importation model expects (0.9
       per import) against the observed ones, the imports and the places added up
       over 2011-2025 (a state with no import or no place with cases is not shown:
       a zero cannot sit on a log axis)

The imports are the state-level totals of script 08 and the places with cases are
those of all the case records, not only of the analysis dataset
(outbreak_size.counties_per_import). The importation model seeds 0.9 places per
import (the places with at least one import over the expected imports of
empirical_importation_*_samples.pkl); the ratio of the data, about 1 until 2024, was
about 1.9 in 2025 and the straight line of 2021-2025 gives about 2.1 for 2026.

It reads the data only (no model fit). Writes
figures/figure_supplemental_counties_per_import.png and .pdf and
figures/table_supplemental_counties_per_import.csv (the imports, the places with
cases and their ratio of each year, and the straight line) and
figures/table_supplemental_counties_per_import_by_state.csv (panel c).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from matplotlib import rc

from outbreak_size.counties_per_import import (
    count_places_with_cases,
    counties_per_import,
    read_case_records,
    read_state_year_imports,
    straight_line_trend,
)
from outbreak_size.importation import load_future_importation_draws
from outbreak_size.model_colors import STATISTICAL_COLOR

root = os.path.dirname(os.path.dirname(__file__))
data_dir = os.path.join(root, "data")
fig_dir = os.path.join(root, "figures")

font = {"family": "Nimbus Roman", "size": 28}
rc("font", **font)

YEARS = list(range(2011, 2026))
# the years the straight line is fitted to: those of the projections' seeding (params.yml)
with open(os.path.join(root, "params.yml")) as f:
    FIT_YEARS = list(yaml.safe_load(f)["future_seeding"]["rho_fit_years"])
TREND_TARGET = 2026
IMPORTS_COLOR = "#bdbdbd"
PLACES_COLOR = "#525252"


def setup_axes(axes):
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.get_xaxis().tick_bottom()
        ax.get_yaxis().tick_left()
        ax.tick_params(axis="x", direction="out")
        ax.tick_params(axis="y", direction="out")
        for spine in ax.spines.values():
            spine.set_position(("outward", 5))
        ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.2, y=1.08):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=24,
        fontweight="bold",
        va="top",
        ha="right",
    )


if __name__ == "__main__":
    records = read_case_records(data_dir)
    state_imports = read_state_year_imports(data_dir)

    # the places with a case per import the importation model seeds: the places
    # with an import (the sum of the importation probabilities) over the expected
    # imports, from the draws of the projection rows (the draws the seeding of
    # the projections uses)
    model_probability, model_counts, _ = load_future_importation_draws(
        os.path.join(root, "outputs")
    )
    MODEL_PLACES_PER_IMPORT = float(
        model_probability.mean(axis=0).sum() / model_counts.mean(axis=0).sum()
    )
    print(
        f"places the importation model seeds per import: {MODEL_PLACES_PER_IMPORT:.3f}"
    )

    places_by_year = count_places_with_cases(records)
    imports_by_year = {
        int(year): int(n)
        for year, n in state_imports.group_by("year")
        .agg(n=pl.col("imports").sum())
        .iter_rows()
    }
    ratio = counties_per_import(places_by_year, imports_by_year, YEARS)
    trend = {
        year: straight_line_trend(ratio, FIT_YEARS, year)
        for year in [*FIT_YEARS, TREND_TARGET]
    }
    print(
        "places with cases per import: "
        + ", ".join(f"{year} {ratio[year]:.2f}" for year in YEARS)
    )
    print(
        f"straight line of {FIT_YEARS[0]}-{FIT_YEARS[-1]}: "
        f"{TREND_TARGET} {trend[TREND_TARGET]:.2f}"
    )
    geometric_mean = float(
        np.exp(np.mean([np.log(ratio[y]) for y in range(2011, 2025)]))
    )
    print(f"geometric mean of 2011-2024: {geometric_mean:.2f}")

    pl.DataFrame(
        {
            "year": [*YEARS, TREND_TARGET],
            "imports": [*(imports_by_year[y] for y in YEARS), None],
            "places_with_cases": [*(places_by_year[y] for y in YEARS), None],
            "places_per_import": [*(ratio[y] for y in YEARS), None],
            "straight_line_2021_2025": [
                *(trend.get(y) for y in YEARS),
                trend[TREND_TARGET],
            ],
        }
    ).write_csv(
        os.path.join(fig_dir, "table_supplemental_counties_per_import.csv")
    )

    # panel c: the imports and the places with cases of each state, 2011-2025 added up
    by_state = (
        state_imports.filter(pl.col("year").is_in(YEARS))
        .group_by("state")
        .agg(imports=pl.col("imports").sum())
        .join(
            records.filter(
                (pl.col("cases") > 0)
                & pl.col("county").is_not_null()
                & pl.col("year").is_in(YEARS)
            )
            .group_by("state", "year")
            .agg(n=pl.struct("state", "county").n_unique())
            .group_by("state")
            .agg(places_with_cases=pl.col("n").sum()),
            on="state",
            how="full",
            coalesce=True,
        )
        .fill_null(0)
        .sort("state")
    )
    by_state.write_csv(
        os.path.join(
            fig_dir, "table_supplemental_counties_per_import_by_state.csv"
        )
    )
    shown = by_state.filter(
        (pl.col("imports") > 0) & (pl.col("places_with_cases") > 0)
    )
    print(f"states shown in panel c: {shown.height} of {by_state.height}")

    fig, ax = plt.subplots(1, 3, figsize=(30, 9))
    setup_axes(ax)

    a = ax[0]
    x = np.array(YEARS)
    w = 0.4
    a.bar(
        x - w / 2,
        [imports_by_year[y] for y in YEARS],
        w,
        color=IMPORTS_COLOR,
        label="International imports",
    )
    a.bar(
        x + w / 2,
        [places_by_year[y] for y in YEARS],
        w,
        color=PLACES_COLOR,
        label="Counties with cases",
    )
    a.set_xticks(YEARS[::2])
    a.set_xticks(YEARS, minor=True)
    a.tick_params(axis="x", labelsize=22)
    a.set_xlabel("Year")
    a.set_ylabel("Count (N)")
    a.legend(loc="upper left", edgecolor="black", fontsize=24)

    b = ax[1]
    fit_years = np.array(FIT_YEARS)
    b.plot(
        fit_years,
        [ratio[y] for y in FIT_YEARS],
        "-",
        color="gray",
        lw=1.5,
        zorder=1,
    )
    b.scatter(
        fit_years,
        [ratio[y] for y in FIT_YEARS],
        color="black",
        s=130,
        zorder=3,
        label="Counties with cases per import",
    )
    b.axhline(1, color="black", lw=1.5, ls="--")
    b.plot(
        [FIT_YEARS[0], TREND_TARGET],
        [trend[FIT_YEARS[0]], trend[TREND_TARGET]],
        "--",
        color=STATISTICAL_COLOR,
        lw=3,
        label=f"Trend fitted to {FIT_YEARS[0]}-{FIT_YEARS[-1]}",
    )
    b.set_xticks([*FIT_YEARS, TREND_TARGET])
    b.set_xlim(FIT_YEARS[0] - 0.3, TREND_TARGET + 0.3)
    b.tick_params(axis="x", labelsize=22)
    b.set_xlabel("Year")
    b.set_ylabel("Counties with cases\nper import")
    b.set_ylim(0, 2.6)
    b.legend(loc="upper left", edgecolor="black", fontsize=22)

    c = ax[2]
    lim = [0.7, 600]
    c.plot(lim, lim, "--", color="black", lw=1.5)
    c.scatter(
        MODEL_PLACES_PER_IMPORT * shown["imports"].to_numpy(),
        shown["places_with_cases"].to_numpy(),
        color=PLACES_COLOR,
        s=90,
        alpha=0.6,
        linewidths=0,
        zorder=3,
    )
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(lim)
    c.set_ylim(lim)
    ticks = [1, 3, 10, 30, 100, 300]
    c.set_xticks(ticks)
    c.set_xticklabels([str(t) for t in ticks])
    c.set_yticks(ticks)
    c.set_yticklabels([str(t) for t in ticks])
    c.minorticks_off()
    c.tick_params(axis="both", labelsize=22)
    c.set_xlabel("Counties with cases the model expects")
    c.set_ylabel("Counties with cases observed")

    for axis, letter in zip(ax, "abc"):
        panel_letter(axis, letter)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(
            os.path.join(
                fig_dir, f"figure_supplemental_counties_per_import.{ext}"
            ),
            dpi=300,
            bbox_inches="tight",
        )
    print("wrote figures/figure_supplemental_counties_per_import.{png,pdf}")
