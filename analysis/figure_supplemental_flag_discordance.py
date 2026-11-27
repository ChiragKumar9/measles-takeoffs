"""
Where the statistical and the mechanistic model flag different places (outbreak
cases of the places with a case, the highest 10% of their scores flagged,
2022-2026): for the places with 10+ outbreak cases that at least one of the models
flagged, the percentile of each model's score among the places with a case (a; the
flagged places are those right of the dashed line, at or above the 90th
percentile), how many of the outbreak cases of the places with 10+ outbreak cases
are in the highest x% of the places of each model, on average over the years (b),
and how the places only one of them flagged differ in their sociodemographic
characteristics (c).

Reads outputs/flag_discordance_places.csv (2022-2025) and
outputs/flag_discordance_places_2026.csv (the cases of 2026 to date), both written by
table_flag_discordance_places.py: the places with 10+ outbreak cases, with the
group each belongs to (flagged by the headline statistical or mechanistic model,
chosen with 06b_choose_headline_models.py, by both, or by neither), their
covariates and the percentile of each model's score. The scores of the other
places and of the other models are not saved. Panel c shows only the covariates
on which the places only one model flagged differ by at least MIN_GAP percentile
points; all of them are in outputs/flag_discordance_covariate_percentiles.csv.
Writes figures/figure_supplemental_flag_discordance.{png,pdf}.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import rc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from outbreak_size.flag_discordance import (
    COVARIATES,
    LEVEL,
    MECHANISTIC_SCORE,
    OUTCOME,
    PLACES_FILE_NAME,
    PLACES_FILE_NAME_2026,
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
        fontsize=24,
        fontweight="bold",
        va="top",
        ha="right",
    )


def print_disagreements(flagged):
    """Prints the places only one model flagged, each with the percentile of
    both models' scores among the places with a case of the year, and how often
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
            f"places with {LEVEL}+ outbreak cases that only the {only} model "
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
                f"{row[OUTCOME]} outbreak cases; "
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
    """Panel a: one row for each place with 10+ outbreak cases that a model
    flagged (the largest outbreak on top): the percentile of the score of each
    model among the places with a case of the year, the flag line, and the
    outbreak cases."""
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
        s=170,
        color=MECHANISTIC_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    ax_dots.scatter(
        statistical,
        y,
        s=170,
        color=STATISTICAL_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    # the places right of the line are those a model flags
    ax_dots.axvline(100 * (1 - SHARE), color="black", ls="--", lw=1.8)
    ax_dots.set_xlim(0, 101)
    ax_dots.set_xticks(range(0, 101, 20))
    ax_dots.set_ylim(-1, n)
    ax_dots.set_yticks([])
    ax_dots.set_xlabel(
        "Risk percentile of the place's\noutbreak-case score", fontsize=24
    )
    ax_dots.set_ylabel(
        f"Places with {LEVEL}+ outbreak cases flagged by at least one model\n"
        "(largest outbreak on top)"
    )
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
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        edgecolor="black",
        fontsize=20,
    )
    ax_cases.barh(y, places[OUTCOME].to_numpy(), color="#9e9e9e", height=0.8)
    ax_cases.set_xscale("log")
    ax_cases.set_ylim(-1, n)
    ax_cases.set_yticks([])
    ax_cases.set_xlabel("Outbreak cases")
    ax_cases.spines["left"].set_visible(False)


# the rankings of panel b: label, score, colour, line width. The mechanistic
# ranking of the outbreak cases is the ranking by vaccine coverage (the same
# places in the same order), so it stands for the coverage ranking too
CURVES = (
    ("Statistical", STATISTICAL_SCORE, STATISTICAL_COLOR, 5),
    (
        "Mechanistic (same ranking as vaccine coverage)",
        MECHANISTIC_SCORE,
        MECHANISTIC_COLOR,
        5,
    ),
    ("Population size", POPULATION_SCORE, POPULATION_COLOR, 3.5),
    ("Prior cases", PRIOR_CASES_SCORE, PRIOR_CASES_COLOR, 3.5),
)
# the values written to the right of the dashed line are at least this far
# apart (percentage points of the y axis)
LABEL_GAP = 7


def spread_labels(values, gap=LABEL_GAP):
    """The heights of labels for `values`, each as close to its value as the
    others allow: from the highest down, a label is at most `gap` below the
    one above."""
    order = np.argsort(values)[::-1]
    heights = np.array(values, dtype=float)
    for above, below in zip(order[:-1], order[1:]):
        heights[below] = min(heights[below], heights[above] - gap)
    return heights


def plot_cases_found(ax, grouped):
    """Panel b: for each ranking (the two models and the two baselines), the
    share (%) of the outbreak cases of the places with 10+ outbreak cases that
    are in the places it ranks in the highest x% of the places with a case of
    the year, x on the axis, averaged over the years that have such a place
    (every year the same weight)."""
    curves = {}
    for name, score, color, width in CURVES:
        curve, places = mean_cases_found(
            grouped, f"{score} percentile", SHARES
        )
        curves[name] = curve
        ax.plot(100 * SHARES, curve, color=color, lw=width, label=name)
    flag = int(np.argmin(np.abs(SHARES - SHARE)))
    ax.axvline(100 * SHARE, color="black", ls="--", lw=1.8)
    values = [curves[name][flag] for name, *_ in CURVES]
    colors = [color for _, _, color, _ in CURVES]
    ax.scatter(
        [100 * SHARE] * len(CURVES),
        values,
        s=220,
        color=colors,
        edgecolor="white",
        linewidth=2,
        zorder=5,
    )
    # the statistical value is written above-left of the line (its curve
    # continues to the right), the others to the right, apart from each other
    ax.annotate(
        f"{values[0]:.0f}%",
        (100 * SHARE, values[0]),
        xytext=(-14, 10),
        textcoords="offset points",
        fontsize=26,
        color=colors[0],
        fontweight="bold",
        ha="right",
    )
    for value, height, color in zip(
        values[1:], spread_labels(values[1:]), colors[1:]
    ):
        ax.text(
            100 * SHARE + 0.5,
            height,
            f"{value:.0f}%",
            fontsize=26,
            color=color,
            fontweight="bold",
            va="center",
        )
    none = [str(y) for y in YEARS if y not in places]
    ax.text(
        0.98,
        0.98,
        f"Mean of the yearly curves: {', '.join(str(y) for y in places)}\n"
        f"({', '.join(str(n) for n in places.values())} places with {LEVEL}+ "
        "cases" + (f"; {', '.join(none)} had none)" if none else ")"),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=19,
    )
    ax.set_xlim(0, 100 * SHARES.max())
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, int(100 * SHARES.max()) + 1, 5))
    ax.set_xlabel(
        "Places flagged: the top x% of each ranking\n"
        "(% of the places with a case)",
        fontsize=24,
    )
    ax.set_ylabel(
        "Outbreak cases in the flagged places\n"
        f"(% of the cases in the {LEVEL}+ places; mean of the years)"
    )
    ax.legend(loc="lower right", edgecolor="black", fontsize=22)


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
    shown = sorted(
        different_covariates(summary, MIN_GAP),
        key=lambda c: -abs(
            medians[(c, "Statistical only")] - medians[(c, "Mechanistic only")]
        ),
    )
    summary.with_columns(
        (pl.col("Covariate").is_in(shown)).alias(
            f"Shown (medians at least {MIN_GAP} points apart)"
        )
    ).write_csv(covariate_path)
    print(f"covariates shown in panel c: {shown}")
    print(
        f"no difference of {MIN_GAP}+ points: {[c for c in COVARIATES if c not in shown]}"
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
    ax.set_yticklabels([COVARIATES[c] for c in shown], fontsize=24)
    ax.tick_params(axis="x", labelsize=26)
    ax.set_ylim(max(len(shown), 1) - 0.4, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel(
        "Percentile among all places of the year\n"
        "(median and interquartile range)",
        fontsize=24,
    )
    ax.legend(
        handles=[Patch(facecolor=COLORS[g], label=g) for g in COMPARED_GROUPS],
        loc=(0.0, 1.03),
        edgecolor="black",
        fontsize=22,
        ncol=len(COMPARED_GROUPS),
    )


def make_figure(grouped, out_path, covariate_path):
    """Draws the figure from the places with 10+ outbreak cases
    (flag_discordance.discordance_places: their group, the percentile of each
    model's score and of each covariate) and saves it as out_path.png and
    out_path.pdf; the percentiles of every covariate go to covariate_path."""
    flagged = grouped.filter(pl.col("group") != "Neither")
    print(
        f"{grouped.height} places with {LEVEL}+ outbreak cases, "
        f"{flagged.height} of them flagged; groups:",
        grouped["group"].value_counts().rows(),
    )
    print_disagreements(flagged)

    fig = plt.figure(figsize=(30, 31))
    grid = fig.add_gridspec(
        3,
        4,
        width_ratios=[0.8, 0.25, 0.5, 1.5],
        height_ratios=[0.85, 0.85, 1.25],
        wspace=0.1,
        hspace=0.6,
    )
    # a is tall, with the outbreak cases beside it; b and c are in the column
    # at the right, b over two rows
    ax_dots = fig.add_subplot(grid[:, 0])
    ax_cases = fig.add_subplot(grid[:, 1])
    ax_b = fig.add_subplot(grid[0:2, 3])
    ax_c = fig.add_subplot(grid[2, 3])
    for ax in (ax_dots, ax_cases, ax_b, ax_c):
        style(ax)
    plot_flagged_places(ax_dots, ax_cases, flagged)
    plot_cases_found(ax_b, grouped)
    plot_characteristics(ax_c, flagged, covariate_path)
    # b and c are in the same column of the grid (the same width), so the same
    # x puts their letters at the same place
    panel_letter(ax_dots, "a", x=-0.18, y=1.05)
    panel_letter(ax_b, "b", x=-0.2, y=1.03)
    panel_letter(ax_c, "c", x=-0.2, y=1.13)

    fig.savefig(f"{out_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_path}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # 2022-2025 and 2026, from the one script (most cases first; the years of
    # equal cases keep their order)
    parts = []
    for name, script in (
        (PLACES_FILE_NAME, "table_flag_discordance_places.py"),
        (PLACES_FILE_NAME_2026, "table_flag_discordance_places.py"),
    ):
        path = os.path.join(output_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run {script}")
        parts.append(pl.read_csv(path, schema_overrides={"fips": pl.String}))
    grouped = pl.concat(parts).sort(
        OUTCOME, descending=True, maintain_order=True
    )
    make_figure(
        grouped,
        os.path.join(fig_dir, f"figure_supplemental_{STEM}"),
        os.path.join(output_dir, COVARIATE_FILE),
    )
