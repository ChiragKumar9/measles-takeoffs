"""
Where the statistical and the mechanistic model flag different places (all cases
including imports, the highest 20% of the scores of all the places flagged,
2022-2026): for the places with 10+ cases that at least one of the models flagged,
the percentile of each model's score among all the places of the year (a; the
flagged places are those at or above the 80th percentile; the places of 2026 are
ringed), the cases captured by the highest x% of all the
places of each ranking (b), the concentration of the outbreak cases (c: the share
of all the outbreak cases of the places with a case that is in the highest x% of
those places by each ranking), and how the places only one of the models flagged
differ in their sociodemographic characteristics (d).

Reads outputs/flag_discordance_places.csv (the places with 10+ cases, with the group
each belongs to: flagged by the headline statistical or mechanistic model, chosen
with 06b_choose_headline_models.py, by both, or by neither; their covariates and the
percentile of each model's score), outputs/outbreak_concentration_places.csv and
figures/table_supplemental_cases_captured_curves_2022_2026.csv, all written by
table_window_validation.py. Panel d shows only the covariates on which the places
only one model flagged differ by at least MIN_GAP percentile points; all of them are
in outputs/flag_discordance_covariate_percentiles.csv. Writes
figures/figure_supplemental_flag_discordance.{png,pdf}.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import rc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from outbreak_size.flag_discordance import (
    CONCENTRATION_FILE_NAME,
    COVARIATES,
    LEVEL,
    MECHANISTIC_SCORE,
    OUTCOME,
    PLACES_FILE_NAME,
    POPULATION_SCORE,
    PRIOR_CASES_SCORE,
    SHARE,
    STATISTICAL_SCORE,
    covariate_gaps,
    different_covariates,
    discordance_rates,
    group_counts,
    group_medians,
    group_percentiles,
    mean_cases_found,
)
from outbreak_size.model_colors import (
    COVERAGE_COLOR,
    IMPORTS_COLOR,
    MECHANISTIC_COLOR,
    POPULATION_COLOR,
    PRIOR_CASES_COLOR,
    STATISTICAL_COLOR,
)
from outbreak_size.model_selection import BEST_MODEL_YEARS

fig_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)

font = {"family": "Nimbus Roman", "size": 28}
rc("font", **font)

STEM = "flag_discordance"
# panel c shows a covariate if the medians of the places only one model flagged
# differ by at least this many percentile points
MIN_GAP = 10
COVARIATE_FILE = f"{STEM}_covariate_percentiles.csv"
# the font size of the legends (the text of the figure is 28)
LEGEND_SIZE = 28
# the years of the figure: the validation years and 2026
YEARS = [*BEST_MODEL_YEARS, 2026]
# statistical blue and mechanistic orange, the colours of the two models in
# every figure (outbreak_size.model_colors); grey for the places both flag
COLORS = {
    "Both": "#525252",
    "Statistical only": STATISTICAL_COLOR,
    "Mechanistic only": MECHANISTIC_COLOR,
}
# the groups compared on their characteristics: the two groups the models disagree
# on, and the places both flag as the reference
COMPARED_GROUPS = ["Statistical only", "Mechanistic only", "Both"]
# the shares of the places flagged on the x axis of b (fractions): 0 to 30%
SHARES = np.round(np.arange(0, 121) * 0.0025, 4)


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    ax.tick_params(axis="x", direction="out")
    ax.tick_params(axis="y", direction="out")
    for spine in ax.spines.values():
        spine.set_position(("outward", 5))
    ax.set_axisbelow(True)


def panel_letter(ax, letter, x=-0.05, y=1.08):
    return ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=30,
        fontweight="bold",
        va="top",
        ha="right",
    )


def print_disagreements(flagged):
    """Prints the places only one model flagged, each with the percentile of
    both models' scores among all the places of the year, and how often
    the models disagree, among the places with enough cases that at least one of
    them flagged."""
    pct = [
        f"{STATISTICAL_SCORE} percentile",
        f"{MECHANISTIC_SCORE} percentile",
    ]
    for group, only, other in [
        ("Statistical only", "statistical", "mechanistic"),
        ("Mechanistic only", "mechanistic", "statistical"),
    ]:
        print(
            f"places with {LEVEL}+ cases that only the {only} model "
            f"flagged (not the {other} model); percentiles of the statistical "
            "and mechanistic scores:"
        )
        for row in (
            flagged.filter(pl.col("group") == group)
            .sort(
                "year", OUTCOME, descending=[False, True], maintain_order=True
            )
            .iter_rows(named=True)
        ):
            print(
                f"  {row['county']}, {row['state']}, {row['year']}: "
                f"{row[OUTCOME]} cases; "
                f"statistical {row[pct[0]]:.0f}, mechanistic {row[pct[1]]:.0f}"
            )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(
            f"discordance among the {LEVEL}+ case places flagged (top "
            f"{SHARE:.0%}) by at least one model; each share's denominator is "
            "the places the named model flagged:"
        )
        print(
            discordance_rates(group_counts(flagged)).with_columns(
                pl.col("^Of them.*$").mul(100).round(1)
            )
        )


def plot_flagged_places(ax_dots, ax_cases, flagged):
    """Panel a: one row for each place with 10+ cases that a model flagged (the
    largest outbreak on top): the percentile of the score of each model among all
    the places of the year, and the cases. The places of the last year are ringed
    in black."""
    places = flagged.sort(
        OUTCOME, "year", descending=[True, False], maintain_order=True
    )
    n = places.height
    y = np.arange(n)[::-1]
    statistical = places[f"{STATISTICAL_SCORE} percentile"].to_numpy()
    mechanistic = places[f"{MECHANISTIC_SCORE} percentile"].to_numpy()
    for height, low, high in zip(y, statistical, mechanistic):
        ax_dots.plot([low, high], [height, height], color="lightgray", lw=3)
    ax_dots.scatter(
        mechanistic,
        y,
        s=120,
        color=MECHANISTIC_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    ax_dots.scatter(
        statistical,
        y,
        s=120,
        color=STATISTICAL_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    # the places right of the line are those a model flags
    later = places["year"].to_numpy() == YEARS[-1]
    for scores in (mechanistic, statistical):
        ax_dots.scatter(
            scores[later],
            y[later],
            s=120,
            facecolor="none",
            edgecolor="black",
            linewidth=2.5,
            zorder=5,
        )
    ax_dots.set_xlim(0, 101)
    ax_dots.set_xticks(range(0, 101, 20))
    ax_dots.set_ylim(-1, n)
    ax_dots.set_yticks([])
    ax_dots.set_xlabel(
        "Risk percentile of the place's probability\nof 10+ cases (all cases)",
        fontsize=30,
    )
    ax_dots.spines["left"].set_visible(False)
    ax_dots.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=STATISTICAL_COLOR,
                markersize=14,
                label="Statistical",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=MECHANISTIC_COLOR,
                markersize=14,
                label="Mechanistic",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markerfacecolor="none",
                markeredgecolor="black",
                markeredgewidth=2.5,
                markersize=14,
                label=f"{YEARS[-1]} place",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        edgecolor="black",
        fontsize=LEGEND_SIZE,
    )
    ax_cases.barh(y, places[OUTCOME].to_numpy(), color="#9e9e9e", height=0.8)
    ax_cases.set_xscale("log")
    ax_cases.set_ylim(-1, n)
    ax_cases.set_yticks([])
    ax_cases.set_xlabel("Cases")
    ax_cases.spines["left"].set_visible(False)


# the rankings of panel b: label, score, colour, line width. The mechanistic
# ranking of the outbreak cases is the ranking by vaccine coverage (the same
# places in the same order), so it stands for the coverage ranking too
# the first three rows of the covariate panel, always
ALWAYS_SHOWN = ["estimated_mmr_cov", "nonmed_exempt_pct", "med_exempt_pct"]
CURVES = (
    ("Statistical", STATISTICAL_SCORE, STATISTICAL_COLOR, 5),
    (
        "Mechanistic (same ranking\nas vaccine coverage)",
        MECHANISTIC_SCORE,
        MECHANISTIC_COLOR,
        5,
    ),
    ("Population size", POPULATION_SCORE, POPULATION_COLOR, 3.5),
    ("Prior cases", PRIOR_CASES_SCORE, PRIOR_CASES_COLOR, 3.5),
)


def plot_cases_found(ax, grouped):
    """The concentration of the outbreak cases: for each ranking (the two
    models and the two baselines), the share (%) of all the outbreak cases of
    the places with a case that are in the places it ranks in the highest x% of
    the places with a case of the year, x on the axis: in the last year (2026;
    solid) and averaged over the years that have such a place (every year the
    same weight; dashed)."""
    last_year = grouped.filter(pl.col("year") == YEARS[-1])
    for name, score, color, width in CURVES:
        mean, _ = mean_cases_found(grouped, f"{score} percentile", SHARES)
        ax.plot(
            100 * SHARES, mean, color=color, lw=0.6 * width, ls="--", zorder=2
        )
        alone, _ = mean_cases_found(last_year, f"{score} percentile", SHARES)
        ax.plot(
            100 * SHARES, alone, color=color, lw=width, label=name, zorder=3
        )
    ax.set_xlim(0, 100 * SHARES.max())
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, int(100 * SHARES.max()) + 1, 5))
    ax.set_xlabel(
        "Places flagged: the top x% of each ranking\n"
        "(% of the places with a case)",
        fontsize=30,
    )
    ax.set_ylabel(
        "Outbreak cases in the flagged places\n(% of all outbreak cases)"
    )


CAPTURED_FILE_NAME = "table_supplemental_cases_captured_curves_2022_2026.csv"
CAPTURED_VERSION = "cases_all_cases_ranking"
# the rankings of the panel that ranks all the places: label, the start of the model
# name in the table of the curves, colour, line width
CAPTURED_CURVES = (
    ("Statistical", "Statistical:", STATISTICAL_COLOR, 5),
    ("Mechanistic", "Mechanistic:", MECHANISTIC_COLOR, 5),
    (
        "Vaccine coverage only",
        "Vaccine coverage rank order",
        COVERAGE_COLOR,
        3.5,
    ),
    ("Population size", "Population size rank order", POPULATION_COLOR, 3.5),
    ("Prior cases", "Prior cases summed since 2011", PRIOR_CASES_COLOR, 3.5),
    ("Imports only", "Import model alone", IMPORTS_COLOR, 3.5),
)


def plot_cases_captured(ax, curves):
    """For each ranking, the share (%) of ALL the cases of a year (imports
    included) that are in the places it ranks highest, x% of ALL the places on the
    axis (no condition on a place having a case): in 2026 (solid) and averaged over
    the years 2022-2026 (every year the same weight; dashed). `curves` is the table
    of table_window_validation.py."""
    x_name, y_name = "Share of the places flagged (%)", "Cases captured (%)"
    version = curves.filter(pl.col("Version") == CAPTURED_VERSION)
    for name, prefix, color, width in CAPTURED_CURVES:
        own = version.filter(pl.col("Model").str.starts_with(prefix))
        mean = own.filter(pl.col("Evaluation") == "2022-2026 mean").sort(
            x_name
        )
        alone = own.filter(pl.col("Evaluation") == str(YEARS[-1])).sort(x_name)
        ax.plot(
            mean[x_name],
            mean[y_name],
            color=color,
            lw=0.6 * width,
            ls="--",
            zorder=2,
        )
        ax.plot(
            alone[x_name],
            alone[y_name],
            color=color,
            lw=width,
            label=name,
            zorder=3,
        )
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 31, 5))
    ax.set_xlabel(
        "Places flagged: the top x% of each ranking\n(% of all places)",
        fontsize=30,
    )
    ax.set_ylabel(
        "All cases in the flagged places\n(% of all cases in the year)"
    )
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], color="black", lw=3),
        Line2D([], [], color="black", lw=3, ls="--"),
    ]
    labels += [f"{YEARS[-1]}", f"{YEARS[0]}-{YEARS[-1]} mean"]
    # above the title, so that it does not cover the curves
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.10),
        edgecolor="black",
        fontsize=LEGEND_SIZE,
        ncol=4,
    )


def plot_characteristics(ax, flagged, covariate_path):
    """Panel c: percentile (among all places of the year) of the
    sociodemographic characteristics of the places in each group: median and
    interquartile range. Only the covariates on which the two groups the models
    disagree on differ are drawn; the percentiles of all of them are saved."""
    summary = group_percentiles(flagged, list(COVARIATES), COMPARED_GROUPS)
    # the covariates with the largest gap between the two groups first
    medians = {
        (row["Covariate"], row["Group"]): row["Median"]
        for row in summary.iter_rows(named=True)
    }
    different = different_covariates(summary, MIN_GAP)
    # the vaccination variables are always the first three rows (MMR coverage,
    # nonmedical exemptions, medical exemptions); the other covariates follow
    # when they differ, the largest gap first
    shown = ALWAYS_SHOWN + sorted(
        (c for c in different if c not in ALWAYS_SHOWN),
        key=lambda c: -abs(
            medians[(c, "Statistical only")] - medians[(c, "Mechanistic only")]
        ),
    )
    summary.with_columns(
        (pl.col("Covariate").is_in(shown)).alias(
            f"Shown (the vaccination variables, and medians at least {MIN_GAP} points apart)"
        )
    ).write_csv(covariate_path)
    print(f"covariates shown in panel c: {shown}")
    print(
        f"no difference of {MIN_GAP}+ points: {[c for c in COVARIATES if c not in different]}"
    )
    # the places only the statistical and only the mechanistic model flagged:
    # medians of every characteristic as percentiles among all places of the
    # year (the panel's scale) and in its own units (fractions: 0.10 = 10
    # percentage points), and whether the percentile gap is over MIN_GAP points
    gaps = covariate_gaps(
        summary,
        group_medians(flagged, list(COVARIATES), COMPARED_GROUPS),
        MIN_GAP,
    ).with_columns(pl.col("Covariate").replace(COVARIATES))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print(
            "medians of the places only the statistical / only the "
            "mechanistic model flagged:"
        )
        print(gaps.with_columns(pl.col(pl.Float64).round(3)))
    # in percentage points, for the characteristics that are percentages or
    # fractions (the rest, a size or a log, have no percentage points)
    to_points = {
        COVARIATES[c]: 100.0 if c.startswith("fraction") else 1.0
        for c in COVARIATES
        if c.startswith("fraction")
        or c in ("estimated_mmr_cov", "nonmed_exempt_pct", "med_exempt_pct")
    }
    points = {
        row["Covariate"]: round(
            row["Gap in own units"] * to_points[row["Covariate"]], 1
        )
        for row in gaps.iter_rows(named=True)
        if row["Covariate"] in to_points
    }
    print(
        "gap in percentage points between the two groups (statistical only "
        f"minus mechanistic only): {points}; more than {MIN_GAP} points: "
        f"{[c for c, v in points.items() if abs(v) > MIN_GAP]}"
    )
    over = gaps.filter(pl.col(f"Gap over {MIN_GAP} points"))
    print(
        f"characteristics whose percentile medians differ by more than "
        f"{MIN_GAP} points between the two groups: "
        f"{over['Covariate'].to_list()}"
    )
    offsets = dict(
        zip(COMPARED_GROUPS, np.linspace(-0.25, 0.25, len(COMPARED_GROUPS)))
    )
    for j, covariate in enumerate(shown):
        for group in COMPARED_GROUPS:
            row = summary.filter(
                (pl.col("Covariate") == covariate) & (pl.col("Group") == group)
            ).row(0, named=True)
            if row["Places"] == 0:
                continue
            ypos = j + offsets[group]
            ax.plot(
                [row["Q1"], row["Q3"]],
                [ypos, ypos],
                color=COLORS[group],
                linewidth=5,
                solid_capstyle="butt",
                zorder=3,
            )
            ax.scatter(
                [row["Median"]],
                [ypos],
                s=260,
                color=COLORS[group],
                edgecolor="white",
                linewidth=2,
                zorder=4,
            )
    ax.axvline(50, color="#9e9e9e", linewidth=1.5, linestyle=":", zorder=1)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([COVARIATES[c] for c in shown], fontsize=30)
    ax.tick_params(axis="x", labelsize=32)
    ax.set_ylim(max(len(shown), 1) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentile among all places of the year", fontsize=30)
    ax.legend(
        handles=[Patch(facecolor=COLORS[g], label=g) for g in COMPARED_GROUPS],
        loc=(0.0, 1.03),
        edgecolor="black",
        fontsize=LEGEND_SIZE,
        ncol=len(COMPARED_GROUPS),
    )


def make_figure(
    grouped, concentration, captured_curves, out_path, covariate_path
):
    """Draws the figure and saves it as out_path.png and out_path.pdf. `grouped`
    holds the places with 10+ cases (flag_discordance.discordance_places: their
    group, the percentile of each model's score among all the places and of each
    covariate), `concentration` the places with a case of the concentration curve
    of the outbreak cases (flag_discordance.concentration_places) and
    `captured_curves` the table of the cases captured among all the places
    (table_window_validation.py). Panel a: the places the models flag; b: the
    cases captured among all places (all cases); c: the concentration of the
    outbreak cases among the places with a case; d: the characteristics of the
    places of a. The percentiles of every covariate go to covariate_path."""
    flagged = grouped.filter(pl.col("group") != "Neither")
    print(
        f"{grouped.height} places with {LEVEL}+ cases, "
        f"{flagged.height} of them flagged; groups:",
        grouped["group"].value_counts().rows(),
    )
    print_disagreements(flagged)

    fig = plt.figure(figsize=(44, 22))
    grid = fig.add_gridspec(
        3,
        6,
        width_ratios=[0.8, 0.25, 0.55, 1.0, 0.25, 1.0],
        height_ratios=[0.85, 0.85, 1.25],
        wspace=0.14,
        hspace=0.9,
    )
    # a is tall, with the cases beside it; b and c over two rows and the
    # characteristics below them
    ax_dots = fig.add_subplot(grid[:, 0])
    ax_cases = fig.add_subplot(grid[:, 1])
    ax_b = fig.add_subplot(grid[0:2, 3])
    ax_c = fig.add_subplot(grid[0:2, 5])
    ax_d = fig.add_subplot(grid[2, 3:6])
    for ax in (ax_dots, ax_cases, ax_b, ax_c, ax_d):
        style(ax)
    plot_flagged_places(ax_dots, ax_cases, flagged)
    plot_cases_captured(ax_b, captured_curves)
    ax_b.set_title("All places, all cases", fontsize=34, pad=30)
    plot_cases_found(ax_c, concentration)
    ax_c.set_title("Places with a case, outbreak cases", fontsize=34, pad=30)
    plot_characteristics(ax_d, flagged, covariate_path)
    panel_letter(ax_dots, "a", x=-0.18, y=1.05)
    panel_letter(ax_b, "b", x=-0.2, y=1.03)
    panel_letter(ax_c, "c", x=-0.2, y=1.03)
    panel_letter(ax_d, "d", x=-0.1, y=1.13)

    # the space between the cases axis of panel a and the names of panel d
    fig.canvas.draw()
    names_left = min(t.get_window_extent().x0 for t in ax_d.get_yticklabels())
    print(
        "space between the cases axis and the names of panel d (inches):",
        round((names_left - ax_cases.get_window_extent().x1) / fig.dpi, 2),
    )
    fig.savefig(f"{out_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_path}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # the places of the figure, most cases first, and the places of the
    # concentration curve (both written by table_window_validation.py)
    paths = [
        os.path.join(output_dir, PLACES_FILE_NAME),
        os.path.join(output_dir, CONCENTRATION_FILE_NAME),
        os.path.join(fig_dir, CAPTURED_FILE_NAME),
    ]
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} is missing: run table_window_validation.py"
            )
    make_figure(
        pl.read_csv(paths[0], schema_overrides={"fips": pl.String}),
        pl.read_csv(paths[1], schema_overrides={"fips": pl.String}),
        pl.read_csv(paths[2], schema_overrides={"Evaluation": pl.String}),
        os.path.join(fig_dir, f"figure_supplemental_{STEM}"),
        os.path.join(output_dir, COVARIATE_FILE),
    )
