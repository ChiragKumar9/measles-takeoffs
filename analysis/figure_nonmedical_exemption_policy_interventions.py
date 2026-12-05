import os
import zipfile
import zlib
from collections.abc import Mapping

from numpyro import enable_x64

enable_x64()

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import polars as pl
import yaml
from matplotlib import rc
from scipy import stats
from shapely.geometry import MultiPolygon, Polygon
from sklearn.linear_model import TheilSenRegressor

from outbreak_size import scenario_tables
from outbreak_size.doses import DOSES_PER_CHILD, kindergarten_cohorts
from outbreak_size.flag_discordance import top_share_flags
from outbreak_size.future_seeding import (
    baseline_risk_by_year,
    load_future_seeding,
)
from outbreak_size.interventions import (
    BENCHMARK_MIN_CASES,
    CAMPAIGN_POINTS,
    MAIN_EXEMPTIONS,
    MAIN_RESIDENTS_GROUP,
    PLACES_SHARES,
    POLICY_SCENARIOS,
    SIZE_POP_SHARES,
    base_file_name,
    build_projection_rows,
    campaign_name,
    comparator_name,
    costs_file_name,
    coverage_change_fit,
    has_uniform,
    open_counties,
    runs_of_the_figure,
    select_strategies,
    state_coverage_changes,
)
from outbreak_size.samples_io import load_samples
from outbreak_size.scenario_clamp import (
    PROTECTIVE,
    cap_to_scenario,
    treated_counties,
)
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS
from outbreak_size.utils import CENSUS_CACHE_PATH, CensusCache
from outbreak_size.validation import require_same_fips

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)
# DRAW_KIND=expected runs the whole analysis on the expected outbreak sizes of
# step 11 (expected_projections_*.npz: the mean of the model given each draw, no
# sampling noise) instead of its sampled ones, and writes its figures and tables
# to figures/expected_value, next to (never over) those of the sampled version
DRAW_KIND = os.environ.get("DRAW_KIND", "predictions")
if DRAW_KIND not in ("predictions", "expected"):
    raise ValueError(
        f"DRAW_KIND must be predictions or expected, not {DRAW_KIND!r}"
    )
# the interventions are capped at their scenario, which is read as script 11 saved it (scenario_clamp); False
# gives the draws of the interventions as script 11 saved them
CLAMP_DRAWS = True
fig_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
if DRAW_KIND == "expected":
    fig_dir = os.path.join(fig_dir, "expected_value")
    os.makedirs(fig_dir, exist_ok=True)

font = {"family": "Nimbus Roman", "size": 28}
rc("font", **font)

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

FUTURE_YEARS = [2027, 2028, 2029, 2030]
# The cases a strategy averts are signed ((baseline - intervention) of the draws), so that nothing in the
# figure depends on the order of the draws. With CLAMP_DRAWS (above) an intervention has in the counties it
# changes at most the cases of the same county in its scenario (scenario_clamp), so a county averts at
# least 0 in every draw.

DIRECT_COLOR = "#298C8C"
TOTAL_COLOR = "#800074"


def setup_plot(nrows, ncols):
    fig, ax = plt.subplots(nrows, ncols, figsize=(16, 20))
    if nrows * ncols == 1:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.get_xaxis().tick_bottom()
        ax.get_yaxis().tick_left()
        ax.tick_params(axis="x", direction="out")
        ax.tick_params(axis="y", direction="out")
        for spine in ax.spines.values():
            spine.set_position(("outward", 5))
        ax.set_axisbelow(True)
        return ax
    for temp in ax.flatten():  # type: ignore
        temp.spines["top"].set_visible(False)
        temp.spines["right"].set_visible(False)
        temp.get_xaxis().tick_bottom()
        temp.get_yaxis().tick_left()
        temp.tick_params(axis="x", direction="out")
        temp.tick_params(axis="y", direction="out")
        for spine in temp.spines.values():
            spine.set_position(("outward", 5))
        temp.set_axisbelow(True)
    return fig, ax


def map_fips_code_data(
    fips, vals, fig, ax, cbar_label, cbar_type, point_data=None
):
    counties = gpd.read_file(
        os.path.join(data_dir, "cb_2020_us_county_20m.shp")
    )
    states = gpd.read_file(os.path.join(data_dir, "cb_2020_us_state_20m.shp"))

    exclude_fips = ["60", "66", "69", "72", "78"]
    counties = counties[~counties["STATEFP"].isin(exclude_fips)]
    states = states[~states["STATEFP"].isin(exclude_fips)]

    def reposition_alaska_hawaii(gdf):
        gdf = gdf.copy()
        alaska_mask = gdf["STATEFP"] == "02"
        if alaska_mask.any():
            alaska_geoms = gdf.loc[alaska_mask, "geometry"].copy()

            def fix_alaska_coords(geom):
                if geom.geom_type == "Polygon":
                    coords = list(geom.exterior.coords)
                    fixed_coords = []
                    for x, y in coords:
                        if x > 0:
                            x = x - 360
                        fixed_coords.append((x, y))
                    return Polygon(fixed_coords)
                elif geom.geom_type == "MultiPolygon":
                    fixed_polygons = []
                    for poly in geom.geoms:
                        coords = list(poly.exterior.coords)
                        fixed_coords = []
                        for x, y in coords:
                            if x > 0:
                                x = x - 360
                            fixed_coords.append((x, y))
                        fixed_polygons.append(Polygon(fixed_coords))
                    return MultiPolygon(fixed_polygons)
                return geom

            alaska_geoms = alaska_geoms.apply(fix_alaska_coords)
            alaska_bounds = alaska_geoms.total_bounds
            alaska_transformed = alaska_geoms.translate(
                xoff=-alaska_bounds[0] - 600, yoff=-alaska_bounds[1] + 80
            ).scale(xfact=0.2, yfact=0.27, origin=(0, 0))
            gdf.loc[alaska_mask, "geometry"] = alaska_transformed

        hawaii_mask = gdf["STATEFP"] == "15"
        if hawaii_mask.any():
            hawaii_bounds = gdf[hawaii_mask].total_bounds
            gdf.loc[hawaii_mask, "geometry"] = gdf.loc[
                hawaii_mask, "geometry"
            ].translate(
                xoff=-hawaii_bounds[0] - 110, yoff=-hawaii_bounds[1] + 25
            )
        return gdf

    counties = reposition_alaska_hawaii(counties)
    states = reposition_alaska_hawaii(states)

    if fips is not None:
        df = pd.DataFrame({"GEOID": fips, "value": vals})
    else:
        df = pd.DataFrame(
            {
                "GEOID": pd.Series(dtype="str"),
                "value": pd.Series(dtype="float"),
            }
        )

    county_data = df[df["GEOID"].str.len() == 5]
    state_data = df[df["GEOID"].str.len() == 2]
    counties_with_data = counties.merge(county_data, how="left")

    if not state_data.empty:
        state_values = dict(zip(state_data["GEOID"], state_data["value"]))

        def fill_state_data(row):
            if pd.isna(row["value"]) and row["STATEFP"] in state_values:
                return state_values[row["STATEFP"]]
            return row["value"]

        counties_with_data["value"] = counties_with_data.apply(
            fill_state_data, axis=1
        )

    has_data_mask = counties_with_data["value"].notna()
    no_data_mask = counties_with_data["value"].isna()

    # geopandas cannot plot an empty frame (every county has a value)
    if bool(no_data_mask.any()):
        counties_with_data[no_data_mask].plot(
            ax=ax, color="lightgrey", linewidth=0.3, edgecolor="grey"
        )

    if cbar_type == "risk":
        norm = mcolors.Normalize(vmin=0, vmax=2300)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "custom", ["#67000d", "#fee0d2"], N=256
        )
    elif cbar_type == "exemptions":
        breakpoints = [-1.0, 2.5, 5.0, 10.0, 15.0, 20.0, 100.0]
        norm = mcolors.BoundaryNorm(
            boundaries=breakpoints,
            ncolors=len(breakpoints) - 1,
        )
        cmap = mcolors.ListedColormap(
            [
                "#fee5d9",
                "#fcbba1",
                "#fc9272",
                "#fb6a4a",
                "#de2d26",
                "#a50f15",
            ]
        )
    elif cbar_type is None:
        cmap = None
        norm = None
    else:
        assert False, f"cbar_type {cbar_type} not recognized"

    if fips is not None:
        counties_with_data[has_data_mask].plot(
            column="value",
            cmap=cmap,
            norm=norm,
            linewidth=0.3,
            ax=ax,
            edgecolor="grey",
            legend=False,
            missing_kwds={"color": "lightgrey"},
        )

    if cbar_type is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(
            sm,
            ax=ax,
            shrink=0.7,
            aspect=20,
            pad=0.0,
            extend="neither",
            orientation="horizontal",
        )
        cbar.set_label(cbar_label, rotation=0, labelpad=0, fontsize=28)
        if cbar_type == "exemptions":
            # midpoint of each bucket (the bar spaces buckets evenly and
            # interpolates within them), so every label is centered on its
            # color block
            cbar.set_ticks([0.75, 3.75, 7.5, 12.5, 17.5, 60])
            cbar.set_ticklabels(
                ["< 2.5%", "2.5%-5%", "5%-10%", "10%-15%", "15%-20%", "≥20%"]
            )
            cbar.ax.tick_params(labelsize=24, rotation=-60, length=0)

    states.boundary.plot(ax=ax, linewidth=1.0, edgecolor="black", alpha=0.8)

    if point_data is not None:
        counties_with_data["centroid"] = counties_with_data.geometry.centroid

    point_df = pd.DataFrame(
        point_data, columns=pd.Index(["GEOID", "point_value"])
    )
    counties_with_points = counties_with_data.merge(
        point_df, on="GEOID", how="inner"
    )

    if not counties_with_points.empty:
        point_values = counties_with_points["point_value"]
        sizes = np.array(list(point_values))
        ax.scatter(
            counties_with_points["centroid"].x,
            counties_with_points["centroid"].y,
            s=sizes,
            c="red",
            alpha=0.4,
            linewidth=0.8,
        )

    if cbar_type is None:
        size_values = [10, 50, 100, 500]
        size_labels = ["10", "50", "100", "500"]
        legend_elements = []
        for size, label in zip(size_values, size_labels):
            legend_elements.append(
                plt.scatter([], [], s=size, c="red", alpha=0.8, label=label)
            )
        ax.legend(
            handles=legend_elements,
            title="Measles cases (N)",
            loc="upper right",
            frameon=False,
            scatterpoints=1,
            ncol=len(size_values),
            bbox_to_anchor=(1.15, 0.035),
        )

    ax.set_axis_off()
    return fig, ax


def coverage_increase_nme_policy_change(df, fig, ax):
    states = {
        "California": 2016,
        "Connecticut": 2022,
        "Maine": 2021,
        "New York": 2019,
    }

    all_dfs = []
    regression_df = []
    for state, year in states.items():
        # each county's coverage change after the ban (the same function
        # that 10_nme_policy_scenarios.py uses for the ban interventions)
        temp = state_coverage_changes(df, state, year)

        temp_regression = temp[
            ["nonmed_exempt_pct", "estimated_mmr_cov_change_policy_year"]
        ].drop_nulls()
        estimator = stats.theilslopes(
            temp_regression["estimated_mmr_cov_change_policy_year"].to_numpy(),
            temp_regression["nonmed_exempt_pct"].to_numpy(),
        )
        temp_regression = pl.DataFrame().with_columns(
            State=pl.lit(state + " only"),
            Year=pl.lit("Policy change year: " + str(year)),
            Slope=pl.lit(estimator[0]),
            Slope_lower=pl.lit(estimator[2]),
            Slope_upper=pl.lit(estimator[3]),
            Intercept=pl.lit(estimator[1]),
            R2=pl.lit(
                np.corrcoef(
                    temp_regression["nonmed_exempt_pct"].to_numpy()
                    * estimator[0]
                    + estimator[1],
                    temp_regression[
                        "estimated_mmr_cov_change_policy_year"
                    ].to_numpy(),
                )[0, 1]
                ** 2
            ),
            N=pl.lit(temp_regression.height),
        )
        regression_df.append(temp_regression)

        temp_regression = temp[
            ["nonmed_exempt_pct", "estimated_mmr_cov_change_1yr"]
        ].drop_nulls()
        estimator = stats.theilslopes(
            temp_regression["estimated_mmr_cov_change_1yr"].to_numpy(),
            temp_regression["nonmed_exempt_pct"].to_numpy(),
        )
        temp_regression = pl.DataFrame().with_columns(
            State=pl.lit(state + " only"),
            Year=pl.lit("1 year after: " + str(year + 1)),
            Slope=pl.lit(estimator[0]),
            Slope_lower=pl.lit(estimator[2]),
            Slope_upper=pl.lit(estimator[3]),
            Intercept=pl.lit(estimator[1]),
            R2=pl.lit(
                np.corrcoef(
                    temp_regression["nonmed_exempt_pct"].to_numpy()
                    * estimator[0]
                    + estimator[1],
                    temp_regression["estimated_mmr_cov_change_1yr"].to_numpy(),
                )[0, 1]
                ** 2
            ),
            N=pl.lit(temp_regression.height),
        )
        regression_df.append(temp_regression)

        if state != "Connecticut":
            temp_regression = temp[
                ["nonmed_exempt_pct", "estimated_mmr_cov_change_2yr"]
            ].drop_nulls()
            estimator = stats.theilslopes(
                temp_regression["estimated_mmr_cov_change_2yr"].to_numpy(),
                temp_regression["nonmed_exempt_pct"].to_numpy(),
            )
            temp_regression = pl.DataFrame().with_columns(
                State=pl.lit(state + " only"),
                Year=pl.lit("2 years after: " + str(year + 2)),
                Slope=pl.lit(estimator[0]),
                Slope_lower=pl.lit(estimator[2]),
                Slope_upper=pl.lit(estimator[3]),
                Intercept=pl.lit(estimator[1]),
                R2=pl.lit(
                    np.corrcoef(
                        temp_regression["nonmed_exempt_pct"].to_numpy()
                        * estimator[0]
                        + estimator[1],
                        temp_regression[
                            "estimated_mmr_cov_change_2yr"
                        ].to_numpy(),
                    )[0, 1]
                    ** 2
                ),
                N=pl.lit(temp_regression.height),
            )
            regression_df.append(temp_regression)

        all_dfs.append(temp)

    # Calculate and print average bumps for each state
    print("\nAverage MMR Coverage Changes by State:")
    print("=" * 60)
    for state, year in states.items():
        state_df = all_dfs[list(states.keys()).index(state)]

        # Policy year change
        policy_change = (
            state_df["estimated_mmr_cov_change_policy_year"]
            .drop_nulls()
            .mean()
        )
        print(f"\n{state} (Policy year: {year}):")
        print(f"  Policy year change: {policy_change:.2f} pp")

        # 1 year after change
        yr1_change = (
            state_df["estimated_mmr_cov_change_1yr"].drop_nulls().mean()
        )
        print(f"  1 year after: {yr1_change:.2f} pp")

    result_df = pl.concat(all_dfs)

    print("\n" + "=" * 60)
    print("Average MMR Coverage Changes Across All Counties:")
    print("=" * 60)

    overall_policy_change = (
        result_df["estimated_mmr_cov_change_policy_year"].drop_nulls().mean()
    )
    print(f"  Policy year change: {overall_policy_change:.2f} pp")

    overall_yr1_change = (
        result_df["estimated_mmr_cov_change_1yr"].drop_nulls().mean()
    )
    print(f"  1 year after: {overall_yr1_change:.2f} pp")

    overall_yr2_change = (
        result_df["estimated_mmr_cov_change_2yr"].drop_nulls().mean()
    )
    print(f"  2 years after: {overall_yr2_change:.2f} pp")

    # Pre-policy NME rates
    print("\n" + "=" * 60)
    print("Pre-Policy Nonmedical Exemption Rates:")
    print("=" * 60)

    for state, year in states.items():
        state_df = all_dfs[list(states.keys()).index(state)]

        # Pre-policy NME rate (from year before policy)
        pre_policy_nme = state_df["nonmed_exempt_pct"].drop_nulls().mean()
        print(f"\n{state} (Pre-policy year: {year - 1}):")
        print(f"  Average NME rate: {pre_policy_nme:.2f}%")

    # Overall pre-policy NME rate across all counties
    overall_pre_policy_nme = result_df["nonmed_exempt_pct"].drop_nulls().mean()
    print("\nAcross all counties in states with policies:")
    print(f"  Average pre-policy NME rate: {overall_pre_policy_nme:.2f}%")

    state_colors = {
        "California": "lightblue",
        "Connecticut": "orange",
        "Maine": "purple",
        "New York": "darkgreen",
    }

    for state in states.keys():
        state_df = result_df.filter(pl.col("state") == state)
        ax.scatter(
            state_df["nonmed_exempt_pct"].to_numpy(),
            state_df["estimated_mmr_cov_change_1yr"].to_numpy(),
            label=state,
            alpha=0.7,
            s=150,
            color=state_colors[state],
        )

    ax.axhline(0, color="k", ls="--")
    ax.set_ylim(-9)
    ax.legend(
        loc=(0.57, 0.02), edgecolor="black", title="Counties in:           "
    )
    ax.set_xlabel("Pre-policy nonmedical exemption rate (%)")
    ax.set_ylabel(
        "Change in MMR coverage after removal of\nnonmedical exemptions (pp)"
    )
    ax.set_xlim(0)

    for year_mode in ["policy_year", "1yr", "2yr"]:
        temp_regression = result_df[
            ["nonmed_exempt_pct", f"estimated_mmr_cov_change_{year_mode}"]
        ].drop_nulls()
        # the pooled line; 10_nme_policy_scenarios.py fits the "1yr" one
        # with the same function to set the coverage gain of a ban
        estimator = coverage_change_fit(
            result_df, f"estimated_mmr_cov_change_{year_mode}"
        )
        temp_regression = pl.DataFrame().with_columns(
            State=pl.lit("All states"),
            Year=pl.lit(
                "Policy change year"
                if year_mode == "policy_year"
                else "1 year after"
                if year_mode == "1yr"
                else "2 years after"
            ),
            Slope=pl.lit(estimator[0]),
            Slope_lower=pl.lit(estimator[2]),
            Slope_upper=pl.lit(estimator[3]),
            Intercept=pl.lit(estimator[1]),
            R2=pl.lit(
                np.corrcoef(
                    temp_regression["nonmed_exempt_pct"].to_numpy()
                    * estimator[0]
                    + estimator[1],
                    temp_regression[
                        f"estimated_mmr_cov_change_{year_mode}"
                    ].to_numpy(),
                )[0, 1]
                ** 2
            ),
            N=pl.lit(temp_regression.height),
        )
        regression_df.append(temp_regression)

    for year_mode in ["policy_year", "1yr", "2yr"]:
        temp_regression = result_df[
            [
                "state",
                "nonmed_exempt_pct",
                f"estimated_mmr_cov_change_{year_mode}",
            ]
        ].drop_nulls()
        temp_regression = temp_regression.to_dummies("state", drop_first=True)
        x_cols = ["nonmed_exempt_pct"] + [
            col for col in temp_regression.columns if col.startswith("state_")
        ]
        X = temp_regression.select(x_cols).to_numpy()
        estimator = TheilSenRegressor(random_state=108).fit(
            X,
            temp_regression[
                f"estimated_mmr_cov_change_{year_mode}"
            ].to_numpy(),
        )
        temp_regression = pl.DataFrame().with_columns(
            State=pl.lit("All states with state fixed effects"),
            Year=pl.lit(
                "Policy change year"
                if year_mode == "policy_year"
                else "1 year after"
                if year_mode == "1yr"
                else "2 years after"
            ),
            Slope=pl.lit(estimator.coef_[0]),
            Slope_lower=pl.lit(None),
            Slope_upper=pl.lit(None),
            Intercept=pl.lit(estimator.intercept_),
            R2=pl.lit(
                estimator.score(
                    X,
                    temp_regression[
                        f"estimated_mmr_cov_change_{year_mode}"
                    ].to_numpy(),
                )
            ),
            N=pl.lit(temp_regression.height),
        )
        regression_df.append(temp_regression)

    regression_df = pl.concat(regression_df)

    x_vals = np.array(ax.get_xlim())
    slope = regression_df.filter(
        (pl.col("State") == "All states") & (pl.col("Year") == "1 year after")
    )["Slope"][0]
    slope_lower = regression_df.filter(
        (pl.col("State") == "All states") & (pl.col("Year") == "1 year after")
    )["Slope_lower"][0]
    slope_upper = regression_df.filter(
        (pl.col("State") == "All states") & (pl.col("Year") == "1 year after")
    )["Slope_upper"][0]
    intercept = regression_df.filter(
        (pl.col("State") == "All states") & (pl.col("Year") == "1 year after")
    )["Intercept"][0]
    y_vals = intercept + slope * x_vals
    ax.plot(x_vals, y_vals, color="black", linewidth=2)
    y_lower = intercept + slope_lower * x_vals
    y_upper = intercept + slope_upper * x_vals
    ax.fill_between(x_vals, y_lower, y_upper, color="grey", alpha=0.3)

    ax.text(
        0.02,
        0.95,
        f"Slope: {slope:.2f} ({slope_lower:.2f}, {slope_upper:.2f})",
        transform=ax.transAxes,
        fontsize=32,
        verticalalignment="top",
    )
    r2 = regression_df.filter(
        (pl.col("State") == "All states") & (pl.col("Year") == "1 year after")
    )["R2"][0]
    ax.text(
        0.02,
        0.85,
        rf"$R^2$: {r2 * 100:.2f}%",
        transform=ax.transAxes,
        fontsize=32,
        verticalalignment="top",
    )
    ax.plot(x_vals, x_vals, color="grey", linestyle="--", linewidth=1)

    regression_df = (
        regression_df.with_columns(
            Slope=pl.when(pl.col("Slope_lower").is_not_null())
            .then(
                pl.col("Slope").round(3).cast(pl.String)
                + " ["
                + pl.col("Slope_lower").round(3).cast(pl.String)
                + ", "
                + pl.col("Slope_upper").round(3).cast(pl.String)
                + "]"
            )
            .otherwise(pl.col("Slope").round(3).cast(pl.String)),
            Intercept=pl.col("Intercept").round(3),
            R2=(pl.col("R2") * 100).round(3),
        )
        .drop(["Slope_lower", "Slope_upper"])
        .rename(
            {
                "Slope": "Slope (95% CI)",
                "Intercept": "Intercept",
                "R2": "R² (%)",
            }
        )
    )

    return regression_df


# --- the strategies -------------------------------------------------------------
# (the ranked lists, the counties each strategy treats and its doses are written by
# 10_nme_policy_scenarios.py, the draws of the interventions that treat every county
# by 11_run_nme_policy_analyses.py). At each intensity (a coverage increase of up to
# +3, +5 or +10 points) every strategy treats whole counties (or whole states) of its
# own ranked list until it reaches the residents of the benchmark, "counties with
# cases" (at least 8 cases in a year); the uniform comparator spends the benchmark's
# doses over every county. A strategy that treats some of the counties of an
# intervention takes their draws from its run and the others' from the run without an
# intervention (scenario_tables.composed_package).
# the order of the violins: no targeting first (the doses spread over every county, then
# counties chosen at random), then roughly from the weaker to the stronger strategies, and
# the largest possible gain (every county raised in full) last
MAIN_ORDER = [
    "uniform",
    "random_counties",
    "highest_nme_states",
    "counties_with_cases",
    "lowest_coverage",
    "highest_nme_counties",
    "highest_risk_states",
    "highest_risk_counties",
    "all_counties",
]
# the main figure is about targeting: it leaves out the uniform comparator (the doses spread over every
# county) and the nationwide increase (every county raised in full), which the supplemental figures show
# (the nationwide increase as a dashed line in figure_nationwide_increase); the random counties are its
# comparison
MAIN_FIGURE_ORDER = [
    s for s in MAIN_ORDER if s not in ("uniform", "all_counties")
]
RANDOM = "random_counties"
# the stream of the seed of the random counties (the other streams of the project: 5, 7, 41, 53, 59)
RANDOM_COUNTIES_STREAM = 61
STRATEGY_LABELS = {
    "uniform": "Doses spread evenly\nacross all counties",
    "all_counties": "All counties (no targeting)",
    "random_counties": "Randomly chosen counties",
    "counties_with_cases": "Counties with previous outbreaks",
    "lowest_coverage": "Lowest-coverage counties",
    "highest_nme_states": "Highest exemption states",
    "highest_nme_counties": "Highest exemption counties",
    "highest_risk_states": "Highest predicted risk states",
    "highest_risk_counties": "Highest predicted risk counties",
    "highest_risk_states_per_person": "Highest predicted risk states, per resident",
    "highest_risk_counties_per_person": "Highest predicted risk counties, per resident",
    "highest_importation_counties": "Counties most likely to receive imported cases",
}
# one hue per criterion (blue: exemptions, purple: predicted risk, magenta: predicted risk per
# resident), the lighter shade for states; green: coverage, amber: past cases, teal: imports;
# grey: the references that do not target (the random counties are not hatched, the two nationwide ones are)
STRATEGY_COLORS = {
    "uniform": "0.6",
    "all_counties": "0.6",
    "random_counties": "0.6",
    "counties_with_cases": "#F59E0B",
    "lowest_coverage": "#10B981",
    "highest_nme_states": "#7FB0F5",
    "highest_nme_counties": "#1D4ED8",
    "highest_risk_states": "#B79CF2",
    "highest_risk_counties": "#5B21B6",
    "highest_risk_states_per_person": "#F472B6",
    "highest_risk_counties_per_person": "#BE185D",
    "highest_importation_counties": "#0E7490",
}
# the columns of the legend: strategies that belong together, the state version first and
# the county version second
LEGEND_COLUMNS = [
    ("random_counties", "uniform"),
    ("all_counties",),
    ("counties_with_cases", "lowest_coverage"),
    ("highest_nme_states", "highest_nme_counties"),
    ("highest_risk_states", "highest_risk_counties"),
    ("highest_risk_states_per_person", "highest_risk_counties_per_person"),
    ("highest_importation_counties",),
]
INTENSITY_TEXT = {points: f"up to +{points} pp" for points in CAMPAIGN_POINTS}
# the transparency of a violin: the overlap of the hatch and the outline stay visible
VIOLIN_ALPHA = 0.55
# the hatch of the uniform comparator (as in figure_validation_and_risk_projections.py: one
# sparse line in translucent black) and of the "all counties" reference (crossed lines)
HATCHES = {"uniform": "/", "all_counties": "x"}
HATCH_COLOR = (0, 0, 0, 0.4)
HATCH_LINEWIDTH = 1.4


def is_uniform(strategy):
    return strategy.startswith("uniform")


def group_min_cases(group):
    """The benchmark size (cases in a year) of a group "n<cases>" of strategies."""
    return int(group[1:])


def read_strategy_inputs(output_dir, baseline_fips):
    """What script 10 wrote, in the order of `baseline_fips`: the costs table
    (cohort, coverage and exemptions of every county), the counties each strategy
    treats ({group: {strategy: share of each county, 0 or 1}}), the doses of every
    strategy by scenario, intensity and year, which counties are open, and the
    ranked lists of the strategies."""
    costs = pl.read_csv(
        os.path.join(output_dir, costs_file_name()),
        schema_overrides={"fips": pl.String},
    )
    position = {fips: i for i, fips in enumerate(costs["fips"])}
    costs = costs.select(
        pl.all().gather([position[fips] for fips in baseline_fips])
    )
    index = {fips: i for i, fips in enumerate(baseline_fips)}
    long = pl.read_csv(
        os.path.join(output_dir, "intervention_strategy_shares.csv"),
        schema_overrides={"fips": pl.String},
    )
    shares = {}
    for group, strategy, fips, share in long.select(
        "group", "strategy", "fips", "share"
    ).iter_rows():
        shares.setdefault(group, {}).setdefault(
            strategy, np.zeros(len(baseline_fips))
        )[index[fips]] = share
    orders = pl.read_csv(
        os.path.join(output_dir, "intervention_strategy_orders.csv"),
        schema_overrides={"unit": pl.String},
    )
    return {
        "costs": costs,
        "shares": shares,
        "doses": pl.read_csv(
            os.path.join(output_dir, "intervention_strategy_doses.csv")
        ),
        "open": open_counties(costs["estimated_mmr_cov"].to_numpy()),
        "orders": {
            name: orders.filter(pl.col("strategy") == name)
            .sort("rank")["unit"]
            .to_list()
            for name in orders["strategy"].unique(maintain_order=True)
        },
    }


def random_county_shares(measure, target, n_draws, rng):
    """(n_draws, n_counties) of 0 and 1: the counties of the random strategy in each posterior draw. Each
    draw puts the counties that can be treated in a random order and treats whole counties from the front
    until what they hold adds up closest to `target` (a tie going to fewer), as the other strategies walk
    their ranked lists (walk_whole_units). `measure` is what the target counts in each county: its
    residents, or 1 for the same number of counties (0 where the county cannot be treated)."""
    measure = np.asarray(measure, dtype=float)
    open_counties = np.flatnonzero(measure > 0)
    order = np.argsort(rng.random((n_draws, len(open_counties))), axis=1)
    reached = np.cumsum(measure[open_counties][order], axis=1)
    kept = np.argmin(np.abs(reached - target), axis=1) + 1
    shares = np.zeros((n_draws, len(measure)), dtype=np.float32)
    shares[:, open_counties] = np.argsort(order, axis=1) < kept[:, None]
    return shares


class Context:
    """What the panels share: the loaders of the draws (_draw_loaders), the importation
    draws of a year, the counties, the inputs of script 10 and a cache of the cases
    each intervention averts (cleared between scenarios: the draws are large)."""

    def __init__(self, output_dir, fips, importation, inputs):
        self.loaders = _draw_loaders(output_dir, fips)
        self.importation = importation
        self.fips = fips
        self.inputs = inputs
        self.cache = {}
        self._random = {}
        rows = pl.read_csv(
            os.path.join(output_dir, "projection_dataset_baseline_2027.csv"),
            schema_overrides={"fips": pl.String},
        )
        require_same_fips(
            rows["fips"].to_list(), fips, "projection rows of 2027"
        )
        self.pop = rows["pop"].to_numpy().astype(float)
        self.states = rows["state"].to_numpy()

    def random_shares(self, group):
        """The counties of the random strategy of a group in every posterior draw: (n_draws, n_counties),
        the same in every panel and intensity (seeded by the group), among the open counties, up to the
        residents of the group's benchmark or its number of counties."""
        if group not in self._random:
            opened = self.inputs["open"]
            if group.startswith("places_"):
                measure, target = (
                    opened.astype(float),
                    float(group.split("_")[1]),
                )
            else:
                measure = self.pop * opened
                target = float(
                    (
                        self.inputs["shares"][group]["counties_with_cases"]
                        * self.pop
                    ).sum()
                )
            rng = np.random.default_rng(
                [
                    params["seed"],
                    RANDOM_COUNTIES_STREAM,
                    zlib.crc32(group.encode()),
                ]
            )
            self._random[group] = random_county_shares(
                measure,
                target,
                self.importation(FUTURE_YEARS[0])[0].shape[0],
                rng,
            )
        return self._random[group]


def _cumulative(cache, base, scenario, years, loaders, importation, fips):
    """`cumulative_averted` of an intervention, kept for the next panel."""
    key = (base, scenario, tuple(years))
    if key not in cache:
        cache[key] = scenario_tables.cumulative_averted(
            loaders[0], loaders[1], scenario, base, years, importation, fips
        )
    return cache[key]


def strategy_base(strategy, points, group, exemptions=MAIN_EXEMPTIONS):
    """The intervention a strategy is composed from: the campaign that treats every
    county, or (the strategy "uniform") the uniform comparator that raises every open county
    by the same points and spends the doses of the benchmark of the group."""
    if is_uniform(strategy):
        if group.startswith(
            "places_"
        ):  # the benchmark of the same number of counties
            return comparator_name(
                points, exemptions=exemptions, places=int(group.split("_")[2])
            )
        if group.startswith(
            "pop"
        ):  # the benchmark of that share of the residents
            return comparator_name(
                points, exemptions=exemptions, residents=int(group[3:])
            )
        return comparator_name(points, group_min_cases(group), exemptions)
    return campaign_name(points, exemptions)


# the risk strategies of a panel of the same residents are ranked per resident (those of a panel of the
# same number of counties by their expected cases); the violin keeps the name and the colour of the risk strategy
PER_RESIDENT = {
    "highest_risk_states": "highest_risk_states_per_person",
    "highest_risk_counties": "highest_risk_counties_per_person",
}


def ranked_as(strategy, group):
    """The strategy of script 10 that the violin of `strategy` shows in the panel of `group`."""
    return (
        strategy
        if group.startswith("places_")
        else PER_RESIDENT.get(strategy, strategy)
    )


def strategy_shares_of(inputs, strategy, group):
    """The share of each county that a strategy treats: 0 or 1 (the open counties for
    the uniform comparator and for "all counties")."""
    if is_uniform(strategy) or strategy == "all_counties":
        return inputs["open"].astype(float)
    return inputs["shares"][group][strategy]


def strategy_draws(
    ctx,
    strategy,
    points,
    group,
    scenario,
    years,
    exemptions=MAIN_EXEMPTIONS,
    shares=None,
):
    """The cases a strategy averts over `years`, in percent of the baseline's cases
    of the scenario, per posterior draw."""
    base = strategy_base(strategy, points, group, exemptions)
    if shares is None:
        shares = (
            ctx.random_shares(group)
            if strategy == RANDOM
            else strategy_shares_of(ctx.inputs, strategy, group)
        )
    averted, total = _cumulative(
        ctx.cache,
        base,
        scenario,
        years,
        ctx.loaders,
        ctx.importation,
        ctx.fips,
    )
    shares = np.asarray(shares, dtype=np.float32)
    # the same counties in every draw (n_counties), or each draw's own counties (n_draws, n_counties)
    treated_averted = (
        averted @ shares
        if shares.ndim == 1
        else (averted * shares).sum(axis=1)
    )
    return 100 * treated_averted.astype(np.float64) / total


def intensity_groups(
    ctx,
    strategies,
    scenario,
    years,
    group,
    exemptions=MAIN_EXEMPTIONS,
    intensities=CAMPAIGN_POINTS,
    extra=None,
):
    """[(tick label, {strategy: draws})] of the violin panel: one group per intensity.
    `extra` ({strategy: shares}) is the counties of strategies script 10 did not write."""
    return [
        (
            INTENSITY_TEXT[points],
            {
                s: strategy_draws(
                    ctx,
                    ranked_as(s, group),
                    points,
                    group,
                    scenario,
                    years,
                    exemptions,
                    shares=(extra or {}).get(s),
                )
                for s in strategies
            },
        )
        for points in intensities
    ]


# --- the violin panels ----------------------------------------------------------


def inside_95(draws):
    """The draws inside their own 95% interval (not clipped to it: clipping would pile
    mass on the edges of the violin)."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return draws[(draws >= low) & (draws <= high)]


def draw_violin(ax, position, draws, color, width, hatch=None):
    """One violin of the figure's convention: the draws inside their 95% interval, a
    translucent body with the outline of its colour (with a `hatch`, as the uniform
    comparator and "all counties" have: the hatch first, the outline on top), the median as
    a dot and the middle 50% as a bar."""
    parts = ax.violinplot(
        [inside_95(draws)],
        positions=[position],
        widths=width,
        showextrema=False,
    )
    body = parts["bodies"][0]
    face = mcolors.to_rgba(color, VIOLIN_ALPHA)
    if hatch:
        body.set(
            facecolor=face,
            edgecolor=HATCH_COLOR,
            linewidth=0,
            alpha=None,
            hatch=hatch,
        )
        ax.add_patch(
            mpatches.Polygon(
                body.get_paths()[0].vertices,
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.4,
            )
        )
    else:
        body.set(facecolor=face, edgecolor=color, linewidth=1.4, alpha=None)
    q25, median, q75 = np.percentile(draws, [25, 50, 75])
    ax.errorbar(
        [position],
        [median],
        yerr=[[median - q25], [q75 - median]],
        fmt="o",
        color="black",
        capsize=10,
        capthick=2,
        elinewidth=3,
        markersize=8,
        zorder=5,
    )


def plot_violin_panel(
    ax,
    groups,
    order,
    tick_size=28,
    ylabel="% of 2027–2030 cases averted",
    zero_line=False,
):
    """Violins of the strategies of `order` in each group of `groups` ([(tick label,
    {strategy: draws})]; a strategy that a group lacks is left blank), the first strategy
    leftmost. `zero_line` draws the line at 0 (for differences)."""
    span = 0.8 / len(order)
    top, bottom = 0.0, 0.0
    for g, (_, draws) in enumerate(groups):
        for i, strategy in enumerate(order):
            if strategy not in draws:
                continue
            draw_violin(
                ax,
                g - 0.4 + span / 2 + i * span,
                draws[strategy],
                STRATEGY_COLORS[strategy],
                span * 0.95,
                hatch=HATCHES.get(strategy),
            )
            top = max(top, float(np.percentile(draws[strategy], 97.5)))
            bottom = min(bottom, float(np.percentile(draws[strategy], 2.5)))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for label, _ in groups], fontsize=tick_size)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(1.08 * bottom, 1.08 * top)  # below 0 only for differences
    if zero_line:
        ax.axhline(0, color="0.35", lw=1.2, zorder=1)
    ax.set_ylabel(ylabel)


def legend_handles(order, labels=None):
    """The patches of the legend of a violin panel, in the order of the violins."""
    handles = []
    for strategy in order:
        text = (labels or STRATEGY_LABELS)[strategy]
        handles.append(
            mpatches.Patch(
                facecolor=mcolors.to_rgba(
                    STRATEGY_COLORS[strategy], VIOLIN_ALPHA
                ),
                edgecolor=HATCH_COLOR
                if strategy in HATCHES
                else STRATEGY_COLORS[strategy],
                hatch=HATCHES.get(strategy),
                linewidth=1.0,
                label=text,
            )
        )
    return handles


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_position(("outward", 5))
    ax.set_axisbelow(True)


def save_figure(fig, path_without_extension):
    with plt.rc_context({"hatch.linewidth": HATCH_LINEWIDTH}):
        for extension in ("png", "pdf"):
            fig.savefig(
                f"{path_without_extension}.{extension}",
                dpi=300,
                bbox_inches="tight",
            )
    plt.close(fig)
    print(f"Saved {path_without_extension}.png and .pdf")


def residents_text(inputs, group, pop):
    """ "~X% of US residents (Y million)": X is the share the group is built for ("pop5" is 5%) and Y the
    residents of the counties its strategies actually reach (the benchmark's, "counties with cases"; whole
    counties come within a point of X)."""
    reached = float(
        (inputs["shares"][group]["counties_with_cases"] * pop).sum()
    )
    return f"~{group[3:]}% of US residents ({reached / 1e6:.0f} million)"


class _ScenarioRuns(Mapping):
    """(scenario, year) -> the draws of the run of step 11 without an intervention (one column per
    county of `baseline_fips`, checked), read when asked for and the last one kept."""

    def __init__(self, read, baseline_fips, scenarios, years):
        self._read = read
        self._fips = baseline_fips
        self._keys = [
            (scenario, year) for scenario in scenarios for year in years
        ]
        self._last = None

    def __getitem__(self, key):
        if key not in self._keys:
            raise KeyError(key)
        if self._last is None or self._last[0] != key:
            scenario, year = key
            pkg = self._read("no_intervention", scenario, year)
            require_same_fips(
                pkg["fips"], self._fips, f"no_intervention {scenario} {year}"
            )
            self._last = (key, pkg["predictions"])
        return self._last[1]

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)


def _draw_loaders(output_dir, baseline_fips):
    """The loaders of the baseline draws of a scenario and year (the run of
    script 11 without an intervention: one column per county of
    `baseline_fips`, checked to be the counties in that order) and of an
    intervention's draws (its fips and predictions), from `output_dir`."""

    def read(intervention, vac_scenario, year):
        """The package of a run: the sampled draws of step 11 or, with
        DRAW_KIND=expected, its expected outbreak sizes (as `predictions`)."""
        if DRAW_KIND == "predictions":
            return load_samples(
                os.path.join(
                    output_dir,
                    f"risk_projections_{intervention}_{vac_scenario}_{year}.npz",
                )
            )
        pkg = load_samples(
            os.path.join(
                output_dir,
                f"expected_projections_{intervention}_{vac_scenario}_{year}.npz",
            )
        )
        pkg["predictions"] = pkg.pop("expected")
        return pkg

    rows = {}  # the rows of a scenario and year, and the starting rows of a run
    covariates = {}

    def run_covariates(intervention, vac_scenario, year):
        """The vaccination covariates (the columns of PROTECTIVE) of each county in a run, in the
        order of `baseline_fips`."""
        key = (intervention, vac_scenario, year)
        if key not in covariates:
            if (vac_scenario, year) not in rows:
                rows[(vac_scenario, year)] = pl.read_csv(
                    os.path.join(
                        output_dir,
                        f"projection_dataset_{vac_scenario}_{year}.csv",
                    ),
                    schema_overrides={"fips": pl.String},
                )
            df = rows[(vac_scenario, year)]
            if intervention != "no_intervention":
                file_name = base_file_name(intervention, vac_scenario)
                if file_name not in rows:
                    rows[file_name] = pl.read_csv(
                        os.path.join(output_dir, file_name),
                        schema_overrides={"fips": pl.String},
                    )
                df = build_projection_rows(df, rows[file_name], intervention)
            require_same_fips(
                df["fips"].to_list(), baseline_fips, f"rows of {key}"
            )
            covariates[key] = {
                column: df[column].to_numpy() for column in PROTECTIVE
            }
        return covariates[key]

    runs = _ScenarioRuns(read, baseline_fips, POLICY_SCENARIOS, FUTURE_YEARS)

    def load_baseline(vac_scenario, year):
        """The draws of a scenario without an intervention, as script 11 saved them."""
        return runs[(vac_scenario, year)]

    def read_clamped(intervention, vac_scenario, year):
        """`read`, with the draws of the run capped at the scenario's (CLAMP_DRAWS; scenario_clamp): in
        the counties the intervention changes at most the cases of the same county in `load_baseline`,
        and in every other county exactly those."""
        pkg = read(intervention, vac_scenario, year)
        if CLAMP_DRAWS:
            pkg["predictions"] = cap_to_scenario(
                pkg["predictions"],
                load_baseline(vac_scenario, year),
                treated_counties(
                    run_covariates(intervention, vac_scenario, year),
                    run_covariates("no_intervention", vac_scenario, year),
                ),
            )
        return pkg

    return load_baseline, read_clamped


LOCATIONS_YEAR = 2027


def _locations(output_dir, columns):
    """The state, county and population of each county, from the 2027
    projection dataset."""
    return (
        pl.read_csv(
            os.path.join(
                output_dir, f"projection_dataset_baseline_{LOCATIONS_YEAR}.csv"
            ),
            schema_overrides={"fips": pl.String},
        )
        .select(columns)
        .unique()
    )


def _county_locations(output_dir):
    """The state, county, population and kindergarten cohort of each county:
    the cohort is a fifth of the population aged 5-9 of the Census vintage of
    the population (outbreak_size.doses), read from the saved Census answers
    (outputs/census_cache.sqlite, a required input of this table)."""
    locations = _locations(output_dir, ["fips", "state", "county", "pop"])
    cohorts = kindergarten_cohorts(
        locations["fips"].to_list(),
        locations["pop"].to_list(),
        LOCATIONS_YEAR,
        CensusCache(CENSUS_CACHE_PATH),
    )
    return locations.with_columns(kindergarten_cohort=pl.Series(cohorts))


def _coverage_change_loader(output_dir):
    """`load(intervention, scenario, year)`: {fips: coverage of the
    intervention minus the scenario's baseline coverage (percentage points)},
    from the same projection rows that script 11 gave the model
    (build_projection_rows of the scenario's projection dataset and the
    intervention base). Each file is read once."""
    projections, bases = {}, {}

    def load(intervention, scenario, year):
        if (scenario, year) not in projections:
            projections[(scenario, year)] = pl.read_csv(
                os.path.join(
                    output_dir, f"projection_dataset_{scenario}_{year}.csv"
                ),
                schema_overrides={"fips": pl.String},
            )
        base_file = base_file_name(intervention, scenario)
        if base_file not in bases:
            bases[base_file] = pl.read_csv(
                os.path.join(output_dir, base_file),
                schema_overrides={"fips": pl.String},
            )
        baseline = projections[(scenario, year)]
        rows = build_projection_rows(baseline, bases[base_file], intervention)
        change = rows["estimated_mmr_cov"] - baseline["estimated_mmr_cov"]
        return dict(zip(baseline["fips"].to_list(), change.to_list()))

    return load


# --- the panels and the supplemental figures ---------------------------------------
# Every figure compares the strategies under two designs: the SAME RESIDENTS (each
# treats whole counties, or whole states, holding the same share of the residents of the
# country: 10%) and the SAME NUMBER OF COUNTIES (each treats the same number of open
# counties: 10% of the counties of the country).
YEARS_ALL = FUTURE_YEARS


def places_group(inputs, share=PLACES_SHARES[1]):
    """The group of strategies that each treat `share` of the counties of the country
    (the main one by default)."""
    return (
        f"places_{round(share * inputs['costs'].height)}_{round(100 * share)}"
    )


def group_title(ctx, group):
    """The title of the panel of a group of strategies: what they have in common."""
    if group.startswith("places_"):
        k = int(group.split("_")[1])
        return f"Equivalent counties ({100 * k / len(ctx.fips):.0f}% of US counties)"
    reached = float(
        (ctx.inputs["shares"][group]["counties_with_cases"] * ctx.pop).sum()
    )
    return f"Equivalent population (~{100 * reached / ctx.pop.sum():.0f}% of US residents)"


def reach_text(ctx, group, order, extra=None):
    """One line under a panel with the strategies that miss what the others have in
    common (whole states cannot be split): the residents or the counties they treat."""
    labels = {**STRATEGY_LABELS}
    values = {}
    for s in order:
        if is_uniform(s) or s in (
            "all_counties",
            RANDOM,
        ):  # the random counties differ in each draw
            continue
        share = (extra or {}).get(s)
        if share is None:
            share = ctx.inputs["shares"][group][ranked_as(s, group)]
        if group.startswith("places_"):
            values[s] = float((share > 0).sum())
        else:
            values[s] = 100 * float((share * ctx.pop).sum()) / ctx.pop.sum()
    if group.startswith("places_"):
        common, unit, tol = (
            float(group.split("_")[1]),
            "counties",
            0.03 * float(group.split("_")[1]),
        )
        text = f"Counties treated by"
    else:
        common = (
            100
            * float(
                (
                    ctx.inputs["shares"][group]["counties_with_cases"]
                    * ctx.pop
                ).sum()
            )
            / ctx.pop.sum()
        )
        unit, tol = "% of residents", 1.5
        text = "Residents treated by"
    off = {s: v for s, v in values.items() if abs(v - common) > tol}
    if not off:
        return None
    mark = "" if unit == "counties" else "%"
    parts = ", ".join(
        f"{labels[s].lower()} {v:.0f}{mark}" for s, v in off.items()
    )
    return f"{text} {parts}; every other strategy {common:.0f}{mark}"


def make_panel(
    ctx,
    group,
    order,
    scenario,
    years,
    exemptions=MAIN_EXEMPTIONS,
    extra=None,
    intensities=CAMPAIGN_POINTS,
):
    """A violin panel: a dict with the groups (one per intensity), the strategies, the
    title, the line under it and the median baseline cases (for the axis on the right).
    `extra` ({strategy: shares}) adds strategies that script 10 did not write."""
    order = [s for s in order if has_uniform(group) or not is_uniform(s)]
    return dict(
        groups=intensity_groups(
            ctx, order, scenario, years, group, exemptions, intensities, extra
        ),
        baseline_cases=float(
            np.median(
                _cumulative(
                    ctx.cache,
                    campaign_name(intensities[0], exemptions),
                    scenario,
                    years,
                    ctx.loaders,
                    ctx.importation,
                    ctx.fips,
                )[1]
            )
        ),
        order=order,
        title=group_title(ctx, group),
        reach=reach_text(ctx, group, order, extra),
        ylabel=None,
    )


def paired_panels(
    ctx,
    order,
    scenario,
    years,
    exemptions=MAIN_EXEMPTIONS,
    extra_by_group=None,
):
    """The two panels of a figure: the same residents and the same number of counties."""
    extra_by_group = extra_by_group or {}
    return [
        make_panel(
            ctx,
            group,
            order,
            scenario,
            years,
            exemptions,
            extra_by_group.get(group),
        )
        for group in (MAIN_RESIDENTS_GROUP, places_group(ctx.inputs))
    ]


def draw_panel(ax, panel, tick_size=28):
    """One violin panel of `make_panel` on `ax`: violins, title, the line under it and the
    axis on the right (the cases that the percent is of, at the median baseline)."""
    dashed = [
        s for s in panel["order"] if s in panel.get("dashed", [])
    ]  # drawn as a dashed line at the median of each group, not as a violin
    groups, order = panel["groups"], panel["order"]
    if dashed:  # the other violins take its room
        order = [s for s in order if s not in dashed]
        groups = [
            (label, {s: d for s, d in draws.items() if s not in dashed})
            for label, draws in panel["groups"]
        ]
    plot_violin_panel(
        ax,
        groups,
        order,
        tick_size=tick_size,
        zero_line=panel.get("zero_line", False),
        **({"ylabel": panel["ylabel"]} if panel.get("ylabel") else {}),
    )
    for s in dashed:
        for g, (_, draws) in enumerate(panel["groups"]):
            if s in draws:
                ax.hlines(
                    float(np.median(draws[s])),
                    g - 0.4,
                    g + 0.4,
                    colors="black",
                    linestyles="--",
                    linewidth=3,
                    zorder=4,
                )
    if panel.get("title"):
        ax.set_title(
            panel["title"],
            fontsize=panel.get("title_size", 34),
            loc="left",
            pad=18,
        )
    if panel.get("reach"):
        ax.set_xlabel(panel["reach"], fontsize=16, labelpad=10)
    cases = panel.get("baseline_cases")
    if cases:
        right = ax.secondary_yaxis(
            "right",
            functions=(lambda p: p * cases / 100, lambda n: n * 100 / cases),
        )
        right.set_ylabel("Median cases averted (N)", rotation=270, va="bottom")
        right.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
        )
        right.spines["right"].set_position(("outward", 5))


def shared_legend(fig, panels, y=0.0, labels=None, title=None):
    """One boxed legend along the bottom of the figure for the strategies of all the
    panels. It has two rows and a column for each criterion (LEGEND_COLUMNS: the state
    version above the county version, the two nationwide references together); a column
    with one strategy is padded with a blank entry so that the rows stay aligned.
    `labels` {strategy: text} replaces the names of STRATEGY_LABELS."""
    order = list(dict.fromkeys(s for p in panels for s in p["order"]))
    handles = dict(
        zip(
            order, legend_handles(order, {**STRATEGY_LABELS, **(labels or {})})
        )
    )
    for s in {
        d for p in panels for d in p.get("dashed", [])
    }:  # the strategies drawn as a dashed line
        if s in handles:
            handles[s] = mlines.Line2D(
                [0],
                [0],
                color="black",
                linestyle="--",
                linewidth=3,
                label="Nationwide increase",
            )
    blank = mpatches.Patch(facecolor="none", edgecolor="none", label=" ")
    entries = []
    for column in LEGEND_COLUMNS:
        if any(s in handles for s in column):
            entries += [handles.get(s, blank) for s in column]
            entries += [blank] * (2 - len(column))
    ncol = len(entries) // 2
    return fig.legend(
        handles=entries,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        edgecolor="black",
        fontsize=22 if ncol <= 4 else 15,
        handlelength=2.6,
        handleheight=1.4,
        labelspacing=0.6,
        columnspacing=1.6,
        title=title,
        title_fontsize=22,
    )


def panel_figure(panels, path, size=None, common_y=True):
    """A figure of violin panels (dicts of make_panel), in a row of 1 or 2, or a 2x2, with
    one boxed legend along the bottom."""
    # one panel; two panels on top of each other; or a 2x2
    rows, cols = {1: (1, 1), 2: (2, 1), 4: (2, 2)}[len(panels)]
    size = size or ((16, 8 * rows) if cols == 1 else (10 * cols, 8 * rows))
    fig, axes = plt.subplots(rows, cols, figsize=size)
    axes = np.atleast_1d(axes).ravel()
    for ax, panel, letter in zip(axes, panels, "abcd"):
        style_axes(ax)
        # the titles of a 2x2 figure are smaller, so that a title stops before the next panel's letter
        draw_panel(
            ax, {"title_size": 24, **panel} if len(panels) == 4 else panel
        )
        if len(panels) > 1:
            ax.text(
                -0.06 if cols == 1 else -0.1,
                1.08,
                letter,
                transform=ax.transAxes,
                fontsize=24,
                fontweight="bold",
                va="top",
                ha="right",
            )
    if common_y:
        low = min(ax.get_ylim()[0] for ax in axes)
        high = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(low, high)
    fig.tight_layout()
    shared_legend(fig, panels, y=-0.01)
    save_figure(fig, path)


# the strategies of the supplement of the sizes: the uniform comparator (where the group has one) and the
# random counties, the main ones, the risk strategies ranked per resident, the counties with the highest
# importation hazard, and all counties
SIZE_ORDER = [
    "uniform",
    "random_counties",
    "highest_nme_states",
    "counties_with_cases",
    "lowest_coverage",
    "highest_nme_counties",
    "highest_risk_states",
    "highest_risk_counties",
    "highest_risk_states_per_person",
    "highest_risk_counties_per_person",
    "highest_importation_counties",
    "all_counties",
]


def importation_shares(ctx, hazard, group):
    """The counties with the highest importation hazard (`hazard`: the probability of at
    least one international import of each county), taken like the other strategies'
    counties: until they reach the residents of the group (or its number of counties)."""
    units = [ctx.fips[i] for i in np.lexsort((np.array(ctx.fips), -hazard))]
    opened = ctx.inputs["open"]
    if group.startswith("places_"):
        measure, target = opened.astype(float), float(group.split("_")[1])
    else:
        measure = ctx.pop * opened
        target = float(
            (
                ctx.inputs["shares"][group]["counties_with_cases"] * ctx.pop
            ).sum()
        )
    return select_strategies(
        {"highest_importation_counties": units},
        {},
        ctx.fips,
        ctx.states,
        measure,
        target,
    )["highest_importation_counties"]


def figure_benchmark_sizes(ctx, seeding, path):
    """The size of the comparison at +5 pp: (a) the same residents: 5% and 20% of US
    residents (the main figure's is 10%), (b) the same number of counties: 5% and 20% of the
    counties of the country (the main figure's is 10%). Besides the main strategies, it
    shows the risk strategies ranked per resident and the counties with the highest
    probability of an importation (seeding.import_probability, the mean over the draws)."""
    hazard = seeding.import_probability().mean(axis=0)
    panels = []
    for title, group_names in (
        (
            "Equivalent population",
            [
                f"pop{round(100 * s)}"
                for s in SIZE_POP_SHARES
                if s != SIZE_POP_SHARES[1]
            ],
        ),
        (
            "Equivalent counties",
            [
                places_group(ctx.inputs, s)
                for s in PLACES_SHARES
                if s != PLACES_SHARES[1]
            ],
        ),
    ):
        groups = []
        for group in group_names:
            extra = {
                "highest_importation_counties": importation_shares(
                    ctx, hazard, group
                )
            }
            groups.append(
                (
                    short_group_label(ctx, group),
                    {
                        s: strategy_draws(
                            ctx,
                            s,
                            5,
                            group,
                            "baseline",
                            YEARS_ALL,
                            shares=extra.get(s),
                        )
                        for s in SIZE_ORDER
                        if has_uniform(group) or not is_uniform(s)
                    },
                )
            )
        panels.append(
            dict(
                groups=groups,
                order=SIZE_ORDER,
                title=title,
                reach=None,
                ylabel=None,
                baseline_cases=float(
                    np.median(
                        _cumulative(
                            ctx.cache,
                            campaign_name(5, MAIN_EXEMPTIONS),
                            "baseline",
                            YEARS_ALL,
                            ctx.loaders,
                            ctx.importation,
                            ctx.fips,
                        )[1]
                    )
                ),
            )
        )
        ctx.cache.clear()
    panel_figure(panels, path, size=(24, 16))


def short_group_label(ctx, group):
    """The tick label of a group in the figure of the sizes."""
    if group.startswith("places_"):
        k = int(group.split("_")[1])
        return f"{k} counties\n({100 * k / len(ctx.fips):.0f}% of US counties)"
    return f"{residents_text(ctx.inputs, group, ctx.pop)}"


def figure_scenarios(ctx, path, group):
    """The main panel in the four other vaccination scenarios (the lists are the
    baseline's; the doses and the cases of each scenario's own coverage), for one design."""
    panels = []
    for scenario in POLICY_SCENARIOS[1:]:
        ctx.cache.clear()
        panel = make_panel(ctx, group, MAIN_ORDER, scenario, YEARS_ALL)
        panel["title"] = (
            f"{VACCINATION_SCENARIO_LABELS[scenario]}\n{group_title(ctx, group)}"
        )
        panels.append(panel)
    ctx.cache.clear()
    panel_figure(panels, path)


def figure_first_and_last_year(ctx, path):
    """The cases of 2027 alone and of 2030 alone (the uniform comparator is matched on
    the doses of the four years), in both designs."""
    panels = []
    for group in (MAIN_RESIDENTS_GROUP, places_group(ctx.inputs)):
        for year in (2027, 2030):
            ctx.cache.clear()
            panel = make_panel(ctx, group, MAIN_ORDER, "baseline", [year])
            panel["title"] = f"Cases of {year} only\n{group_title(ctx, group)}"
            panel["ylabel"] = f"% of {year} cases averted"
            panels.append(panel)
    ctx.cache.clear()
    panel_figure(panels, path, common_y=False)


def figure_proportional_nme(ctx, path):
    """The campaigns when every point of coverage gained also removes the same share of a
    county's nonmedical exemptions (NME x (1 - gain / (100 - coverage))) instead of the
    rate of a ban; the doses are those of the coverage alone. No uniform comparator was run
    for this design."""
    order = [s for s in MAIN_ORDER if not is_uniform(s)]
    panel_figure(
        paired_panels(ctx, order, "baseline", YEARS_ALL, exemptions="prop"),
        path,
    )


def figure_nationwide_increase(ctx, path):
    """Panels c and d of the main figure with the nationwide increase (every county raised in full, "all counties")
    as a dashed line at its median in each group instead of a violin."""
    panels = paired_panels(ctx, MAIN_ORDER, "baseline", FUTURE_YEARS)
    for panel in panels:
        panel["dashed"] = ["all_counties"]
    panel_figure(panels, path)


YEAR_COLORS = [
    "#C6DBEF",
    "#6BAED6",
    "#2171B5",
    "#08306B",
]  # one hue, the later year the darker


def figure_doses(inputs, path):
    """The children vaccinated (doses / 2) by each strategy in each year, in the
    baseline scenario, at each intensity, in both designs."""
    groups = (MAIN_RESIDENTS_GROUP, places_group(inputs))
    fig, axes = plt.subplots(2, 3, figsize=(24, 15), sharex="row")
    for row, group in zip(axes, groups):
        table = inputs["doses"].filter(
            (pl.col("vaccination_scenario") == "baseline")
            & (pl.col("group") == group)
        )
        order = [
            s
            for s in MAIN_ORDER
            if s not in ("all_counties", RANDOM)
            and (has_uniform(group) or not is_uniform(s))
        ]
        strategies = order
        labels = {
            **STRATEGY_LABELS,
            "uniform": STRATEGY_LABELS["uniform"].replace("\n", " "),
        }
        for ax, points in zip(row, CAMPAIGN_POINTS):
            style_axes(ax)
            rows = table.filter(pl.col("intensity_pp") == points)
            left = np.zeros(len(strategies))
            for year, color in zip(YEARS_ALL, YEAR_COLORS):
                children = np.array(
                    [
                        rows.filter(
                            (pl.col("strategy") == s)
                            & (pl.col("year") == year)
                        )["children_vaccinated"].item()
                        / 1e3
                        for s in strategies
                    ]
                )
                ax.barh(
                    range(len(strategies)),
                    children,
                    left=left,
                    color=color,
                    height=0.7,
                    label=str(year),
                )
                left = left + children
            for i, total in enumerate(left):
                ax.text(total, i, f" {total:,.0f}", va="center", fontsize=16)
            ax.set_title(f"{INTENSITY_TEXT[points]}", fontsize=22, loc="left")
            ax.set_xlim(0, 1.18 * max(left))
            ax.set_xlabel("Children vaccinated (thousands)")
            ax.set_yticks(range(len(strategies)))
            ax.set_yticklabels(
                [labels[s] for s in strategies]
                if points == CAMPAIGN_POINTS[0]
                else [],
                fontsize=17,
            )
            ax.invert_yaxis()
        row[0].text(
            -0.5,
            1.15,
            "Same number of counties"
            if group.startswith("places_")
            else "Same residents",
            transform=row[0].transAxes,
            fontsize=22,
            fontweight="bold",
            va="top",
        )
    axes[0][0].legend(
        title="Year",
        edgecolor="black",
        fontsize=16,
        title_fontsize=16,
        loc="lower right",
    )
    fig.tight_layout()
    save_figure(fig, path)


# --- the tables ---------------------------------------------------------------------


def group_description(group):
    """The words of a group of strategies in a table."""
    if group.startswith("places_"):
        return (
            f"each treats the same number of counties ({group.split('_')[1]})"
        )
    if group == f"n{BENCHMARK_MIN_CASES}":
        return f"counties with at least {BENCHMARK_MIN_CASES} cases in a year reach the same residents"
    return f"each treats counties holding {group[3:]}% of US residents"


# the design of a strategy (what the campaign does to the exemptions) in the tables
DESIGN_LABEL = {"link": "", "prop": " (exemptions lowered in proportion)"}
DESIGN_KEY = {"link": "", "prop": "_proportional_nme"}


def strategy_list(
    inputs, groups, exemptions=MAIN_EXEMPTIONS, random_shares=None
):
    """The strategies of the tables: a dict with key, strategy (as script 10 names it),
    label, budget (text), base and shares (every county, in order), for each strategy at each
    intensity in each group, and the uniform comparators (not of a group of the same number of counties).
    With `random_shares` (a function of the group: the counties of the random strategy in every posterior
    draw, as Context.random_shares) the random counties are strategies too, with shares of (n_draws, n_counties)."""
    out = []
    suffix = DESIGN_LABEL[exemptions]
    for group in groups:
        names = [*inputs["shares"][group], "all_counties"]
        if random_shares is not None:
            names += [RANDOM]
        if (
            has_uniform(group) and exemptions != "prop"
        ):  # no uniform comparator was run for it
            names += ["uniform"]
        for points in CAMPAIGN_POINTS:
            for strategy in names:
                out.append(
                    dict(
                        key=(strategy, points, group),
                        strategy=strategy,
                        points=points,
                        group=group,
                        label=STRATEGY_LABELS[strategy] + suffix,
                        budget=f"{INTENSITY_TEXT[points]}; {group_description(group)}",
                        base=strategy_base(
                            strategy, points, group, exemptions
                        ),
                        shares=random_shares(group)
                        if strategy == RANDOM
                        else strategy_shares_of(inputs, strategy, group),
                        exemptions=exemptions,
                    )
                )
    return out


def baseline_county_cases(ctx, scenario, years):
    """The baseline's cases with importations of every county, summed over `years`
    (n_draws, n_counties), as scenario_tables.averted_cases_by_year has them."""
    total = None
    for year in years:
        probability, counts = ctx.importation(year)
        cases = np.asarray(
            ctx.loaders[0](scenario, year), dtype=np.float32
        ) * np.asarray(probability, dtype=np.float32) + np.asarray(
            counts, dtype=np.float32
        )
        total = cases if total is None else total + cases
    return total


def strategy_extras(ctx, strategies, scenario, years, label, paper_top20):
    """The columns of the table of strategies that the effects do not give: the
    residents and counties each treats, the share of those residents inside the
    paper's flagged top 20% of counties, and the share of the baseline's cases that
    are in the counties it treats (median over the draws)."""
    cases = baseline_county_cases(ctx, scenario, years)
    total = cases.sum(axis=1, dtype=np.float64)
    rows = []
    for s in strategies:
        share = np.asarray(s["shares"], dtype=float)
        if (
            share.ndim == 2
        ):  # the random counties: each draw has its own, so the figures are means over the draws
            residents_by_draw = (share * ctx.pop).sum(axis=1)
            residents = float(residents_by_draw.mean())
            top20 = float(
                (
                    (share * ctx.pop * paper_top20).sum(axis=1)
                    / residents_by_draw
                ).mean()
            )
            located = (
                100
                * (cases * share.astype(np.float32)).sum(
                    axis=1, dtype=np.float64
                )
                / total
            )
        else:
            residents = float((share * ctx.pop).sum())
            top20 = float((share * ctx.pop * paper_top20).sum()) / residents
            located = (
                100
                * (cases @ share.astype(np.float32)).astype(np.float64)
                / total
            )
        rows.append(
            dict(
                vaccination_scenario=label,
                strategy=s["label"],
                budget=s["budget"],
                strategy_key=s["strategy"] + DESIGN_KEY[s["exemptions"]],
                group=s["group"],
                intensity_pp=s["points"],
                residents_treated=residents,
                pct_of_us_residents=100 * residents / ctx.pop.sum(),
                pct_residents_in_papers_top20=100 * top20,
                pct_of_baseline_cases_in_treated_counties=float(
                    np.median(located)
                ),
            )
        )
    return pl.DataFrame(rows)


def check_doses_against_script_10(national, doses_table, scenario_labels):
    """The doses of the table (the coverage change of each run, from scenario_tables) are
    those script 10 computed from the cohort and the coverage of each scenario."""
    code = {label: name for name, label in scenario_labels.items()}
    mine = national.filter(
        ~pl.col("strategy_key").str.starts_with(RANDOM)
    ).with_columns(  # script 10 writes no doses for the random counties, in either design
        vaccination_scenario=pl.col("vaccination_scenario").replace_strict(
            code
        ),
        # the doses are those of the coverage gain, whatever the design does to the exemptions
        strategy_key=pl.col("strategy_key").str.replace(
            r"_proportional_nme$", ""
        ),
    )
    joined = mine.join(
        doses_table.select(
            "vaccination_scenario",
            "group",
            "strategy",
            "intensity_pp",
            "year",
            "doses",
        ).rename({"doses": "doses_script_10", "strategy": "strategy_key"}),
        on=[
            "vaccination_scenario",
            "group",
            "strategy_key",
            "intensity_pp",
            "year",
        ],
        how="left",
    )
    assert joined["doses_script_10"].null_count() == 0, (
        "a strategy of the table has no doses in script 10's table"
    )
    worst = float(
        (
            (joined["doses"] - joined["doses_script_10"]).abs()
            / joined["doses_script_10"].clip(lower_bound=1.0)
        ).max()
    )
    print(
        f"CHECK: the doses of the table agree with script 10's (largest relative difference {worst:.2e})"
    )
    assert worst < 1e-6


def create_strategy_tables(
    ctx,
    scenarios,
    years,
    locations,
    load_coverage_change,
    national_path,
    state_path,
):
    """The nationwide table (S4) and the state table (S5b) of the strategies: the
    main group of every scenario, and the other groups of strategies and the
    proportional-NME variant in the baseline scenario."""
    inputs = ctx.inputs
    main_group = MAIN_RESIDENTS_GROUP
    other_groups = [g for g in inputs["shares"] if g != main_group]
    county_risk = pl.read_csv(
        os.path.join(output_dir, "assembled_projection_results.csv"),
        schema_overrides={"fips": pl.String},
    ).filter(pl.col("type") == "projection")
    score = dict(
        zip(county_risk["fips"], county_risk["unconditioned_count_rank"])
    )
    paper_top20 = top_share_flags(
        np.array([score[f] for f in ctx.fips]), 0.2
    ).astype(float)
    nationals, states, extras = [], [], []
    for scenario in scenarios:
        ctx.cache.clear()
        strategies = strategy_list(
            inputs, [main_group], random_shares=ctx.random_shares
        )
        if scenario == "baseline":
            strategies += strategy_list(
                inputs, other_groups, random_shares=ctx.random_shares
            )
            both = [main_group, places_group(inputs)]
            strategies += strategy_list(
                inputs,
                both,
                exemptions="prop",
                random_shares=ctx.random_shares,
            )
        label = VACCINATION_SCENARIO_LABELS[scenario]
        national, state = scenario_tables.strategy_effects(
            strategies,
            scenario,
            years,
            ctx.loaders[0],
            ctx.loaders[1],
            load_coverage_change,
            ctx.importation,
            ctx.fips,
            locations,
            label,
        )
        nationals.append(national)
        states.append(state)
        extras.append(
            strategy_extras(
                ctx, strategies, scenario, years, label, paper_top20
            )
        )
    extra = pl.concat(extras)
    keys = ["vaccination_scenario", "strategy", "budget"]
    national = (
        pl.concat(nationals)
        .join(extra, on=keys, how="left")
        .with_columns(
            children_vaccinated=pl.col("doses") / DOSES_PER_CHILD,
            cumulative_children_vaccinated=pl.col("cumulative_doses")
            / DOSES_PER_CHILD,
            cumulative_pct_averted_per_1pct_of_residents=pl.col(
                "cumulative_pct_averted_median"
            )
            / pl.col("pct_of_us_residents"),
        )
    )
    check_doses_against_script_10(
        national, inputs["doses"], VACCINATION_SCENARIO_LABELS
    )
    state_table = pl.concat(states).join(
        extra.select(keys + ["strategy_key", "group", "intensity_pp"]),
        on=keys,
        how="left",
    )
    national.write_csv(national_path)
    state_table.write_csv(state_path)
    print(f"Strategy tables saved to {national_path} and {state_path}")
    return national


TABLE_LABELS = {
    campaign_name(
        p, MAIN_EXEMPTIONS
    ): f"Raise coverage by up to {p}pp in every county and lower the exemption rate with it, then the scenario's trend resumes"
    for p in CAMPAIGN_POINTS
}


def create_intervention_effects_table(
    bases,
    scenarios,
    years,
    ctx,
    locations,
    scenario_labels,
    load_coverage_change,
    output_path,
):
    """The county table (S5a) of the interventions that treat every county: the
    effect of a county treated whole. A strategy treats a share of a county, and the
    share of its effect is the same share of every statistic of the table; the county is
    treated by each strategy of the main group in the columns share_<strategy>."""
    load_baseline, load_intervention = ctx.loaders

    def composed(intervention, scenario, year):
        # the counties the intervention does not change have the baseline's draws
        pkg = load_intervention(intervention, scenario, year)
        require_same_fips(
            pkg["fips"], ctx.fips, f"{intervention} {scenario} {year}"
        )
        return scenario_tables.composed_package(
            load_baseline(scenario, year), pkg
        )

    table = scenario_tables.county_intervention_effects(
        bases,
        scenarios,
        years,
        load_baseline,
        composed,
        locations,
        ctx.importation,
        None,
        ctx.fips,
        scenario_labels,
        TABLE_LABELS,
        load_coverage_change,
        False,
    )
    main = ctx.inputs["shares"][MAIN_RESIDENTS_GROUP]
    wide = pl.DataFrame(
        {
            "fips": ctx.fips,
            **{f"share_{name}": share for name, share in main.items()},
        }
    )
    table = table.join(wide, on="fips", how="left")
    table.write_csv(output_path)
    print(f"County table saved to {output_path}")
    return table


def check_runs(output_dir, kind, main_only, years=FUTURE_YEARS):
    """Stop at the start if a run of script 11 that the figure reads is missing or cut off
    (a file that is not a readable archive): the figure would stop on it much later."""
    names = [
        f"{'risk' if kind == 'predictions' else 'expected'}_projections_{base}_{scenario}_{year}.npz"
        for base, scenario in runs_of_the_figure(main_only)
        for year in years
    ]
    bad = []
    for name in names:
        path = os.path.join(output_dir, name)
        if not os.path.exists(path):
            bad.append(f"missing {name}")
        elif not zipfile.is_zipfile(path):
            bad.append(f"unreadable {name}")
    if bad:
        raise FileNotFoundError(
            f"{len(bad)} of the {len(names)} runs of script 11 (VAX_BASES, VAX_SCENARIOS) are not usable: "
            + "; ".join(bad[:4])
            + (" ..." if len(bad) > 4 else "")
        )


if __name__ == "__main__":
    # FIGURE_PARTS=main,supplements,tables (all by default) runs some of the parts
    PARTS = set(
        os.environ.get("FIGURE_PARTS", "main,supplements,tables").split(",")
    )
    if not PARTS <= {"main", "supplements", "tables"}:
        raise ValueError(f"unknown FIGURE_PARTS: {sorted(PARTS)}")
    check_runs(output_dir, DRAW_KIND, main_only=PARTS == {"main"})
    plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH

    # -------------------------------------------------------------------------
    # Load shared data: the seeding of the future years (the places with cases per
    # import and the imports of 2025, each with its spread, the places beyond the
    # imports placed by the local risk of the baseline projections;
    # outbreak_size.future_seeding): every figure and table below takes the
    # importation draws of a year from it, as a function of the year
    # -------------------------------------------------------------------------
    seeding = load_future_seeding(
        output_dir,
        data_dir,
        params["future_seeding"],
        params["seed"],
        baseline_risk_by_year(
            output_dir, params["validation_globals_prior_sd"]
        ),
    )
    baseline_fips = seeding.fips
    for future_year in FUTURE_YEARS:
        print(seeding.describe(future_year))
    importation = scenario_tables.importation_for_year(seeding, None)

    # what script 10 wrote; the draws of script 11 are loaded where they are
    # used, one year at a time (several GB together)
    inputs = read_strategy_inputs(output_dir, baseline_fips)
    ctx = Context(output_dir, baseline_fips, importation, inputs)
    main_group = MAIN_RESIDENTS_GROUP
    ctx.cache.clear()

    if "main" in PARTS:
        # Three rows: the top one has two subplots (a, b), the others one wide subplot each
        # (c and d)
        fig = plt.figure(figsize=(20, 28))

        gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.1, 1, 1])

        # Top row: two subplots
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])

        # Two bottom rows, each as wide as the figure: the same residents (c) on top of
        # the same number of counties (d)
        ax_c = fig.add_subplot(gs[1, :])
        ax_d = fig.add_subplot(gs[2, :])

        # Apply styling to all axes
        for ax in [ax_a, ax_b, ax_c, ax_d]:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.get_xaxis().tick_bottom()
            ax.get_yaxis().tick_left()
            ax.tick_params(axis="x", direction="out")
            ax.tick_params(axis="y", direction="out")
            for spine in ax.spines.values():
                spine.set_position(("outward", 5))
            ax.set_axisbelow(True)

        # -------------------------------------------------------------------------
        # Subplot a: map of NME rates
        # -------------------------------------------------------------------------
        ax_a.text(
            -0.05,
            1.28,
            "a",
            transform=ax_a.transAxes,
            fontsize=24,
            fontweight="bold",
            va="top",
            ha="right",
        )

        # load the NME data for the map: the latest observed value of each county
        # (a county with no value of its own gets its state's), not the value
        # brought forward to 2026 that the model uses
        df = pl.read_csv(
            os.path.join(data_dir, "2026_vaccination_data.csv"),
            schema_overrides={"fips": pl.String},
        ).filter(pl.col("fips").str.len_chars() == 5)

        print(df["nonmed_exempt_pct_observed"].describe())
        print(
            df.filter(
                ~pl.col("state").is_in(
                    ["California", "Connecticut", "Maine", "New York"]
                )
            )["nonmed_exempt_pct_observed"].describe()
        )

        map_fips_code_data(
            df["fips"],
            df["nonmed_exempt_pct_observed"],
            fig,
            ax_a,
            cbar_label="Nonmedical exemption rate (%)",
            cbar_type="exemptions",
            point_data=None,
        )

        # -------------------------------------------------------------------------
        # Subplot b: coverage change vs NME policy
        # -------------------------------------------------------------------------
        ax_b.text(
            -0.05,
            1.08,
            "b",
            transform=ax_b.transAxes,
            fontsize=24,
            fontweight="bold",
            va="top",
            ha="right",
        )
        # the state values the imputation filled in are left out of the ban estimate
        vac_df = pl.read_csv(
            os.path.join(data_dir, "processed_vaccinations_data.csv"),
            schema_overrides={
                "fips": pl.String,
                "estimated_mmr_cov": pl.Float64,
                "nonmed_exempt_pct": pl.Float64,
            },
        ).filter(~pl.col("_is_imputed"))
        regression_df = coverage_increase_nme_policy_change(
            vac_df,
            fig,
            ax_b,
        )
        regression_df.write_csv(
            os.path.join(
                fig_dir,
                "table_supplemental_mmr_coverage_change_nme_policy_interventions.csv",
            )
        )

        # -------------------------------------------------------------------------
        # Subplots c and d: each strategy treats the places that hold 10% of the residents of
        # the country (c; the risk strategies ranked per resident), or the same number of
        # counties (d; ranked by expected cases), at each intensity
        # (baseline vaccination scenario)
        # -------------------------------------------------------------------------
        panel_c, panel_d = paired_panels(
            ctx, MAIN_FIGURE_ORDER, "baseline", FUTURE_YEARS
        )
        print(
            "\nMedian % of the cases of 2027-2030 averted, baseline scenario:"
        )
        for name, panel in (
            ("same residents", panel_c),
            ("same counties", panel_d),
        ):
            for label, draws in panel["groups"]:
                print(
                    f"  {name}, {label}: "
                    + "; ".join(
                        f"{s} {np.median(d):.1f}" for s, d in draws.items()
                    )
                )
        for ax, panel, letter in ((ax_c, panel_c, "c"), (ax_d, panel_d, "d")):
            draw_panel(ax, panel)
            ax.text(
                -0.05,
                1.12,
                letter,
                transform=ax.transAxes,
                fontsize=24,
                fontweight="bold",
                va="top",
                ha="right",
            )
        # the same axis in both
        top = max(ax_c.get_ylim()[1], ax_d.get_ylim()[1])
        bottom = min(
            ax_c.get_ylim()[0], ax_d.get_ylim()[0]
        )  # some violins reach below 0
        ax_c.set_ylim(bottom, top)
        ax_d.set_ylim(bottom, top)
        fig.tight_layout()
        shared_legend(fig, [panel_c, panel_d], y=0.0)
        save_figure(
            fig,
            os.path.join(
                fig_dir, "figure_nonmedical_exemption_policy_interventions"
            ),
        )
        ctx.cache.clear()

    if "supplements" in PARTS:
        prefix = os.path.join(fig_dir, "figure_supplemental_nme_policy_")
        # the benchmark's size (same residents) and the share of counties (same counties)
        figure_benchmark_sizes(ctx, seeding, prefix + "sizes")
        ctx.cache.clear()
        # the four other vaccination scenarios, in each design
        figure_scenarios(ctx, prefix + "scenarios_same_residents", main_group)
        figure_scenarios(
            ctx, prefix + "scenarios_same_counties", places_group(inputs)
        )
        # the cases of the first and the last year only
        figure_first_and_last_year(ctx, prefix + "first_and_last_year")
        # the doses and the children vaccinated, by year
        figure_doses(inputs, prefix + "doses_by_year")
        # the campaigns that lower the exemptions in proportion
        figure_proportional_nme(ctx, prefix + "proportional_nme")
        ctx.cache.clear()
        # the nationwide increase as a dashed line (not in the main figure)
        figure_nationwide_increase(ctx, prefix + "nationwide_increase")
        ctx.cache.clear()

    if "tables" in PARTS:
        locations = _county_locations(output_dir)
        load_coverage_change = _coverage_change_loader(output_dir)
        # S5a: the effect of every county treated whole, in each campaign the
        # strategies are made of (the uniform comparators' nationwide effects are in S4)
        create_intervention_effects_table(
            [campaign_name(p, MAIN_EXEMPTIONS) for p in CAMPAIGN_POINTS],
            POLICY_SCENARIOS,
            FUTURE_YEARS,
            ctx,
            locations,
            VACCINATION_SCENARIO_LABELS,
            load_coverage_change,
            os.path.join(
                fig_dir,
                "supplemental_data_s5a_intervention_effects_by_county.csv",
            ),
        )
        ctx.cache.clear()
        # S4 (nationwide) and S5b (by state): the strategies at each intensity
        create_strategy_tables(
            ctx,
            POLICY_SCENARIOS,
            FUTURE_YEARS,
            locations,
            load_coverage_change,
            os.path.join(
                fig_dir,
                "supplemental_data_s4_nationwide_vaccine_scenarios_interventions_summary.csv",
            ),
            os.path.join(
                fig_dir,
                "supplemental_data_s5b_intervention_effects_by_state.csv",
            ),
        )
