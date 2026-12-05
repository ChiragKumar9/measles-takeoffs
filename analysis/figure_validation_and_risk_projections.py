from numpyro import enable_x64

enable_x64()

import argparse
import os
import pickle

import geopandas as gpd
import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import polars as pl
import yaml
from matplotlib import rc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import MultiPolygon, Polygon

from outbreak_size import scenario_tables
from outbreak_size.concentration import (
    GRID,
    MECHANISTIC,
    STATISTICAL,
    average_over_years,
    observed_curve,
    self_ranked_curves,
    top_share,
    world_band,
    year_world_curves,
)
from outbreak_size.flag_discordance import COVARIATES, risk_classes
from outbreak_size.future_seeding import (
    baseline_risk_by_year,
    draw_seeding,
    make_future_seeding,
    seeded_total_draws,
    world_cases,
)
from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    read_headline_models,
)
from outbreak_size.headline_panels import (
    PERFORMANCE_METRICS,
    performance_values,
)
from outbreak_size.importation import future_importation_draws
from outbreak_size.model_colors import (
    IMPORTS_COLOR,
    MECHANISTIC_COLOR,
    PRIOR_CASES_COLOR,
    STATISTICAL_COLOR,
)
from outbreak_size.model_designs import training_years
from outbreak_size.model_selection import (
    BEST_MODEL_YEARS,
    COVERAGE_RANK_MODEL_NAME,
    PRIOR_CASES_MODEL_NAME,
)
from outbreak_size.prior_cases import place_key, prior_cases_score
from outbreak_size.ranking import (
    percentile_of_scores,
    risk_percentile,
    top_share_count,
)
from outbreak_size.samples_io import LazyDraws, load_samples
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS
from outbreak_size.validation import keep_rows, validation_file_name
from outbreak_size.window_scores import capture_curve
from outbreak_size.year_rows import observed_county_years, validation_year_rows

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)
fig_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")

font = {"family": "Nimbus Roman", "size": 28}
rc("font", **font)

# read analysis params yaml
with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]
NATIONAL_CASES_2026 = params["national_cases_2026"]

# the headline models of the panels (chosen with 06b_choose_headline_models.py)
# are read from outputs/headline_models.json where the main program starts
# panel a: a place with 10+ cases is an outbreak; S1's window of years it
# shows, and the later year, scored by table_headline_2026_validation.py
PERFORMANCE_LEVEL = 10
EARLIER_WINDOW = "2022-2025"
LATER_YEAR = 2026
HEADLINE_2026_TABLE = os.path.join(
    fig_dir, "table_supplemental_headline_2026_validation.csv"
)
# the national count of the cases of 2026 that panel b shows as the observed number
OBSERVED_2026_LABEL = "Observed\n(December)"


def panel_letter(ax, letter, x=-0.05, y=1.08):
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


def plot_violin(ax, values, x, color, width):
    """A violin of the central 95% of `values` at x, with their median and
    interquartile range. Fewer than three different values have no density to
    draw: only the median is."""
    values = np.asarray(values)
    median = np.median(values)
    if np.unique(values).size < 3:
        ax.scatter([x], [median], color=color, s=60, zorder=5)
        return
    lower, upper = np.percentile(values, [2.5, 97.5])
    body = ax.violinplot(
        values[(values >= lower) & (values <= upper)],
        positions=[x],
        widths=width,
        showextrema=False,
    )
    for pc in body["bodies"]:
        pc.set_facecolor(color)
        pc.set_edgecolor(color)
        pc.set_alpha(0.3)
    q1, q3 = np.percentile(values, [25, 75])
    ax.errorbar(
        x,
        median,
        yerr=[[median - q1], [q3 - median]],
        fmt="o",
        markersize=7,
        ecolor=color,
        color=color,
        capsize=5,
        capthick=2,
    )


# the transparency of the bars of the earlier years and of the later year (the
# later year is the lighter in both conditions)
EARLIER_ALPHA, LATER_ALPHA = 0.95, 0.50
# the hatch of the outbreak cases: one sparse line in translucent black, the
# same on both shades
HATCH = "/"
HATCH_COLOR = (0, 0, 0, 0.4)
HATCH_LINEWIDTH = 1.4
# the gap between the all-cases bars and the outbreak-cases bars of a metric, in
# bar widths (the gap between two metrics is larger than twice this gap)
CONDITION_GAP = 0.4  # 0.6 looked too wide
BAR_WIDTH = 0.1


def plot_performance_bars(ax, values, earlier_period, later_period):
    """
    Panel a: the performance of the two models (performance_values) in each
    metric. A metric has eight bars, the two models alternating: all cases in
    the earlier years, all cases in the later year, a gap, then the outbreak
    cases in the same two periods. The later period is lighter and outbreak
    cases are hatched. Three boxed legends above the axes say what the colour,
    the shade and the hatch mean.
    """
    colors = {
        "Statistical": STATISTICAL_COLOR,
        "Mechanistic": MECHANISTIC_COLOR,
    }
    bars = [
        (condition, period, model)
        for condition in ("All cases", "Outbreak cases")
        for period in (earlier_period, later_period)
        for model in colors
    ]
    # the position of each bar in bar widths: the outbreak cases after the gap
    offsets = [j + (CONDITION_GAP if j >= 4 else 0) for j in range(len(bars))]
    outer_gap = 1 - (offsets[-1] + 1) * BAR_WIDTH
    assert outer_gap >= 2 * CONDITION_GAP * BAR_WIDTH, (
        "the bars of a metric are too wide for the gap between the metrics"
    )
    with plt.rc_context({"hatch.linewidth": HATCH_LINEWIDTH}):
        for i, metric in enumerate(PERFORMANCE_METRICS):
            for j, (condition, period, model) in enumerate(bars):
                row = values.filter(
                    (pl.col("metric") == metric)
                    & (pl.col("model") == model)
                    & (pl.col("condition") == condition)
                    & (pl.col("period") == period)
                )
                assert row.height == 1, (metric, model, condition, period)
                value = row["value"][0]
                lower, upper = row["lower"][0], row["upper"][0]
                color = colors[model]
                x = i + (offsets[j] - offsets[-1] / 2) * BAR_WIDTH
                face = mcolors.to_rgba(
                    color,
                    EARLIER_ALPHA if period == earlier_period else LATER_ALPHA,
                )
                if condition == "Outbreak cases":
                    # the hatch, then the outline on top
                    ax.bar(
                        x,
                        value,
                        width=BAR_WIDTH,
                        facecolor=face,
                        edgecolor=HATCH_COLOR,
                        linewidth=0,
                        hatch=HATCH,
                    )
                    ax.bar(
                        x,
                        value,
                        width=BAR_WIDTH,
                        fill=False,
                        edgecolor=color,
                        linewidth=1.5,
                    )
                else:
                    ax.bar(
                        x,
                        value,
                        width=BAR_WIDTH,
                        facecolor=face,
                        edgecolor=color,
                        linewidth=1.5,
                    )
                if not (np.isnan(lower) or np.isnan(upper)):
                    ax.errorbar(
                        x,
                        value,
                        yerr=[[value - lower], [upper - value]],
                        fmt="none",
                        ecolor="black",
                        capsize=3,
                        elinewidth=1.5,
                        alpha=0.8,
                    )
    ax.set_xticks(range(len(PERFORMANCE_METRICS)))
    ax.set_xticklabels(list(PERFORMANCE_METRICS))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Performance (%)")
    # three boxed legends above the axes, each with its title at the left: the
    # model (colour), the years (shade) and the cases (plain or hatched, in
    # the grey of the shades, so that the hatch is the only difference)
    grey = "#6e6e6e"
    legends = [
        (
            "Model:",
            [
                Patch(facecolor=c, edgecolor=c, label=m)
                for m, c in colors.items()
            ],
            0.0,
        ),
        (
            "Years:",
            [
                Patch(
                    facecolor=mcolors.to_rgba(grey, EARLIER_ALPHA),
                    edgecolor=grey,
                    label=earlier_period.replace("-", "–"),
                ),
                Patch(
                    facecolor=mcolors.to_rgba(grey, LATER_ALPHA),
                    edgecolor=grey,
                    label=later_period,
                ),
            ],
            0.2,
        ),
        (
            "Cases:",
            [
                Patch(
                    facecolor=mcolors.to_rgba(grey, LATER_ALPHA),
                    edgecolor=grey,
                    linewidth=1.5,
                    label="All cases",
                ),
                Patch(
                    facecolor=mcolors.to_rgba(grey, LATER_ALPHA),
                    edgecolor=(0.3, 0.3, 0.3, 0.7),
                    hatch=HATCH,
                    linewidth=1.5,
                    label="Outbreak cases",
                ),
            ],
            0.4,
        ),
    ]
    with plt.rc_context({"hatch.linewidth": HATCH_LINEWIDTH}):
        for k, (title, handles, left) in enumerate(legends):
            legend = ax.legend(
                handles=handles,
                title=title,
                alignment="left",
                loc="lower left",
                bbox_to_anchor=(left, 1.02),
                edgecolor="black",
                borderaxespad=0,
                fontsize=22,
                title_fontsize=22,
                handlelength=2.2,
                handleheight=1.2,
            )
            if k < len(legends) - 1:
                ax.add_artist(legend)


def tight_log_limits(low, high):
    """The limits of a log axis: the log tick (1, 2, ... 9 x a power of ten)
    just below `low` to the one just above `high`."""
    low_unit = 10 ** np.floor(np.log10(low))
    high_unit = 10 ** np.floor(np.log10(high))
    return (
        np.floor(low / low_unit) * low_unit,
        np.ceil(high / high_unit) * high_unit,
    )


def plot_2026_totals(ax, observed, statistical, mechanistic):
    """Panel b: the cases of 2026 in all places together, observed so far (the
    star) and as the two models predict them (draws seeded with the places with
    cases per import and the imports of 2025 and their spread:
    outbreak_size.future_seeding)."""
    ax.scatter(
        0, observed, color="k", marker="*", s=200, zorder=10
    )  # s=550 looked too big
    plot_violin(ax, statistical, 1, STATISTICAL_COLOR, 0.6)
    plot_violin(ax, mechanistic, 2, MECHANISTIC_COLOR, 0.6)
    ax.set_xticks([0, 1, 2])
    # room to the left of the observed point (the star is not on the axis)
    ax.set_xlim(-0.55, 2.5)
    ax.set_xticklabels([OBSERVED_2026_LABEL, "Statistical", "Mechanistic"])
    ax.set_ylabel("2026 nationwide cases (N)")
    ax.set_yscale("log")
    # the limits are the ticks just outside the plotted values (as in panel
    # f); a label at every power of ten inside them
    low = min(
        observed,
        np.percentile(statistical, 2.5),
        np.percentile(mechanistic, 2.5),
    )
    high = max(
        observed,
        np.percentile(statistical, 97.5),
        np.percentile(mechanistic, 97.5),
    )
    bottom, top = tight_log_limits(max(low, 1), high)
    ax.set_ylim(bottom, top)
    ticks = [
        10**k
        for k in range(
            int(np.ceil(np.log10(bottom))), int(np.floor(np.log10(top))) + 1
        )
    ]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:,}" for t in ticks])


# panel c: the all-cases bars of the four rankings in the earlier years and in
# the later year, a small gap between the two periods
PERIOD_GAP = 0.6  # bar steps
BARS_WIDTH, BARS_STEP = 0.093, 0.1  # x units


def plot_performance_bars_all_cases(ax, values, earlier_period, later_period):
    """
    Panel c: the performance (performance_values of the rankings of
    PANEL_C_RANKINGS) in each metric, all cases only. A metric has eight bars:
    the four rankings in the earlier years, a gap, the four rankings in the
    later year (lighter). Two boxed legends (without titles) say what the
    colour and the shade mean.
    """
    colors = {name: color for name, (_, color) in PANEL_C_RANKINGS.items()}
    periods = {earlier_period: EARLIER_ALPHA, later_period: LATER_ALPHA}
    bars = [(period, name) for period in periods for name in colors]
    half = len(bars) // 2
    for i, metric in enumerate(PERFORMANCE_METRICS):
        for k, (period, name) in enumerate(bars):
            row = values.filter(
                (pl.col("metric") == metric)
                & (pl.col("model") == name)
                & (pl.col("condition") == "All cases")
                & (pl.col("period") == period)
            )
            assert row.height == 1, (metric, name, period)
            value, lower, upper = (
                row["value"][0],
                row["lower"][0],
                row["upper"][0],
            )
            shift = PERIOD_GAP / 2 if k >= half else -PERIOD_GAP / 2
            x = i + (k - (len(bars) - 1) / 2 + shift) * BARS_STEP
            ax.bar(
                x,
                value,
                width=BARS_WIDTH,
                facecolor=mcolors.to_rgba(colors[name], periods[period]),
                edgecolor=colors[name],
                linewidth=1.5,
            )
            if not (np.isnan(lower) or np.isnan(upper)):
                ax.errorbar(
                    x,
                    value,
                    yerr=[[value - lower], [upper - value]],
                    fmt="none",
                    ecolor="black",
                    capsize=3,
                    elinewidth=1.5,
                    alpha=0.8,
                )
    ax.set_xticks(range(len(PERFORMANCE_METRICS)))
    ax.set_xticklabels(list(PERFORMANCE_METRICS), fontsize=26)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"Performance,\n{PERFORMANCE_LEVEL}+ cases (%)")
    grey = "#7f7f7f"
    model_legend = ax.legend(
        handles=[
            Patch(facecolor=mcolors.to_rgba(c, 0.7), edgecolor=c, label=name)
            for name, c in colors.items()
        ],
        ncol=len(colors),
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        edgecolor="black",
        borderaxespad=0,
        fontsize=22,
    )
    ax.add_artist(model_legend)
    ax.legend(
        handles=[
            Patch(
                facecolor=mcolors.to_rgba(grey, alpha),
                edgecolor=grey,
                label=period.replace("-", "\u2013"),
            )
            for period, alpha in periods.items()
        ],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.70, 1.03),
        edgecolor="black",
        borderaxespad=0,
        fontsize=22,
    )


def plot_worlds_2026(ax, panel):
    """Panel b: the simulated worlds of 2026 (all cases; `panel` is
    world_panel(...) with show_worlds), the curve of each ranked by its own
    cases, against the observed cases. The imports alone are not drawn."""
    plot_world_panel(ax, {**panel, "imports": None}, True)
    ax.set_title("")
    ax.set_xlabel("Top % of counties")
    ax.set_ylabel("% of cases")
    world_legend(ax, with_imports=False)
    legend = ax.get_legend()
    handles = list(legend.legend_handles)
    legend.remove()
    ax.legend(
        handles,
        ["Observed", "Statistical", "Mechanistic"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        edgecolor="black",
        borderaxespad=0,
        fontsize=22,
        ncol=2,
    )


# the layout of the figure: the heights (inches) of its rows, a spacer row
# between each two (a and b, spacer, c, spacer, d and e, spacer, f), so that
# every gap is the size set here; the space between a and b (the legend of the
# dots sits in it) is TOP_ROW_WSPACE of an axis
FIGURE_ROWS = [5.4, 2.4, 4.2, 1.3, 6.6, 3.5, 5.2]
TOP_ROW_WSPACE = 0.55
# the widest a column of dots may be (x units, each side of its centre)
MAX_SWARM_SPREAD = 0.5


def rows_grid(fig, inches):
    """A column of rows of the heights `inches`; the figure is as tall as they
    add up to, plus the margins."""
    fig.set_size_inches(20, sum(inches) / 0.95)
    return fig.add_gridspec(
        len(inches),
        1,
        height_ratios=inches,
        hspace=0,
        left=0.08,
        right=0.98,
        top=0.99,
        bottom=0.04,
    )


def compress_swarms(swarms, max_spread):
    """Pulls in the dots of any column wider than `max_spread` (x units, each
    side of its centre) towards the centre of the column."""
    for collection, column, _, _ in swarms:
        xy = collection.get_offsets()
        spread = np.abs(xy[:, 0] - column).max()
        if spread > max_spread:
            xy[:, 0] = column + (xy[:, 0] - column) * max_spread / spread
            collection.set_offsets(xy)


def place_panel_letters(fig, axes):
    """The letters of the panels a to f (axes in that order) from where the
    axes are drawn: a and b at one height, d and e at one height just above
    their maps, c, d and f at one x."""
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes
    fig.canvas.draw()
    box = {name: ax.get_position() for name, ax in zip("abcdef", axes)}
    inch = 1 / fig.get_size_inches()[1]
    x_left = box["c"].x0 - 0.07 * box["c"].width
    y_top = max(box["a"].y1, box["b"].y1) + 0.72 * inch
    for letter, x, y in (
        ("a", box["a"].x0 - 0.16 * box["a"].width, y_top),
        ("b", box["b"].x0 - 0.2 * box["b"].width, y_top),
        ("c", x_left, box["c"].y1 + 0.5 * inch),
        ("d", x_left, box["d"].y1 + 0.08 * inch),
        ("e", box["e"].x0 - 0.05 * box["e"].width, box["e"].y1 + 0.08 * inch),
        ("f", x_left, box["f"].y1 + 0.55 * inch),
    ):
        fig.text(
            x,
            y,
            letter,
            fontsize=24,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


# panel a: the four rankings in the order of its columns, with the label of
# each; the vaccine coverage is gold here because its grey (the colour of the
# ranking in the other figures) is the colour of the dots of the legend
PANEL_C_RANKINGS = {
    "Statistical": ("Statistical", STATISTICAL_COLOR),
    "Mechanistic": ("Mechanistic", MECHANISTIC_COLOR),
    "Vaccine coverage only": ("Vaccine\ncoverage only", "#c9a000"),
    "Prior cases": ("Prior\ncases", PRIOR_CASES_COLOR),
}
# the x of the four columns, and the limits of the axis: the statistical,
# the mechanistic and the prior-cases swarms are the widest (many places at the
# top of the ranking), so the coverage column is set between the first two and
# the last
PANEL_C_X = (0.0, 1.3, 2.7, 3.85)
PANEL_C_XLIM = (-0.66, 4.4)
# the number above each column is the % of the cases of 2026 in the top
# TOP_CAPTURED% of the places of its ranking (the dashed line is its cut)
TOP_CAPTURED = 20
# the area of the dot of a place per case (points^2, as in the map of
# figure_measles_burden_overview.py, where the area is the cases); the legend
# shows the same scale
DOT_AREA_PER_CASE = 1.5
LEGEND_CASES = (1, 10, 50, 100, 500)
LEGEND_DOT_COLOR = (0.45, 0.45, 0.45, 0.8)
# the edge of a dot is a darker shade of its colour: a black edge would cover
# the whole of the dots of 1 or 2 cases (about 1.5 points across)
LEGEND_DOT_EDGE = (0.22, 0.22, 0.22)
DOT_EDGE_WIDTH = 0.4


def beeswarm_offsets(heights, areas, points_per_height, gap=0.6):
    """The horizontal offsets (points) that spread dots of `areas` (points^2)
    at `heights` (data units, `points_per_height` points each) so that no two
    overlap, leaving `gap` points between them. The largest dots are placed
    first, at the centre; each next dot goes to the offset closest to the
    centre where it overlaps none of the dots placed before it."""
    heights = np.asarray(heights, dtype=float) * points_per_height
    radii = np.sqrt(np.asarray(areas, dtype=float) / np.pi)
    offsets = np.zeros(len(heights))
    if len(heights) == 0:
        return offsets
    step = radii.min() / 2
    placed = []
    for i in np.lexsort((heights, -radii)):
        if placed:
            x, h, r = np.array(placed).T
        k = 0
        while placed:
            candidates = [0.0] if k == 0 else [k * step, -k * step]
            free = [
                c
                for c in candidates
                if np.all(
                    np.hypot(c - x, heights[i] - h) >= radii[i] + r + gap
                )
            ]
            if free:
                offsets[i] = free[0]
                break
            k += 1
        placed.append((offsets[i], heights[i], radii[i]))
    return offsets


def layout_swarms(ax, swarms):
    """Puts the dots of the swarms (the result of plot_2026_risk_percentiles)
    at the offsets that keep them apart in the size `ax` has now: call it again
    once the layout of the figure is final."""
    box = ax.get_window_extent()
    x_low, x_high = ax.get_xlim()
    y_low, y_high = ax.get_ylim()
    points_per_x = box.width * 72 / ax.figure.dpi / (x_high - x_low)
    points_per_y = box.height * 72 / ax.figure.dpi / (y_high - y_low)
    for collection, column, heights, areas in swarms:
        offsets = beeswarm_offsets(heights, areas, points_per_y)
        collection.set_offsets(
            np.column_stack([column + offsets / points_per_x, heights])
        )


def column_clearances(ax):
    """The space (points) between the dots of each two neighbouring columns of
    panel c: from the right-most edge of a column to the left-most edge of the
    next one (negative if they run into each other)."""
    box = ax.get_window_extent()
    points_per_x = box.width * 72 / ax.figure.dpi / np.diff(ax.get_xlim())[0]
    edges = []
    for collection in ax.collections:
        x = (collection.get_offsets()[:, 0] - ax.get_xlim()[0]) * points_per_x
        radius = np.sqrt(collection.get_sizes() / np.pi)
        edges.append(((x - radius).min(), (x + radius).max()))
    return [left - right for (_, right), (left, _) in zip(edges, edges[1:])]


def label_gaps(ax):
    """The space (points) between each two neighbouring labels of the x axis
    (the figure is drawn to measure the text)."""
    ax.figure.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
    return [
        (right.x0 - left.x1) * 72 / ax.figure.dpi
        for left, right in zip(boxes, boxes[1:])
    ]


def cases_captured(percentiles, cases, top):
    """The % of the cases that are in the places in the top `top`% of a ranking
    (`percentiles`: the percentile of every place, a high percentile is a high
    risk; places tied at the cutoff are all in or all out, a tie that crosses the
    cutoff being left out, as in the table of the cases captured,
    table_window_validation.py); NaN if there is no case."""
    if np.sum(cases) <= 0:
        return float("nan")
    curve = capture_curve(percentiles, cases)
    k = top_share_count(top / 100, len(curve))
    return float(100 * curve[k - 1] / np.sum(cases))


def plot_2026_risk_percentiles(ax, cases, percentiles, captured=None):
    """Panel a: the risk percentile of every place with a case of 2026 so far,
    one column of dots for each ranking in `percentiles` ({name: the percentile
    of every place}); the area of a dot is the cases of the place. `captured`
    ({name: the % of the cases in the top TOP_CAPTURED% of the ranking}) is
    written above the columns, with a dashed line where that top starts.
    Returns the swarms to lay out again (layout_swarms) when the figure layout
    changes."""
    cases = np.asarray(cases)
    with_cases = np.flatnonzero(cases >= 1)
    # the largest dots first, so that the small ones are drawn on top of them
    with_cases = with_cases[np.argsort(-cases[with_cases], kind="stable")]
    areas = DOT_AREA_PER_CASE * cases[with_cases]
    swarms = []
    for column, (name, (_, color)) in enumerate(PANEL_C_RANKINGS.items()):
        heights = np.asarray(percentiles[name])[with_cases]
        collection = ax.scatter(
            np.full(len(heights), PANEL_C_X[column]),
            heights,
            s=areas,
            facecolor=(*mcolors.to_rgb(color), 0.8),
            edgecolor=tuple(0.5 * c for c in mcolors.to_rgb(color)),
            linewidths=DOT_EDGE_WIDTH,
            zorder=3,
            clip_on=False,
        )
        swarms.append((collection, PANEL_C_X[column], heights, areas))
        if captured is not None:
            ax.text(
                PANEL_C_X[column],
                1.065,
                f"{captured[name]:.0f}%",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=30,
                fontweight="bold",
                color=color,
            )
    if captured is not None:
        ax.axhline(
            100 - TOP_CAPTURED,
            color="#7f7f7f",
            linestyle="--",
            linewidth=2,
            zorder=0,
        )
    ax.set_xlim(*PANEL_C_XLIM)
    ax.set_ylim([0, 100])
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(PANEL_C_X)
    ax.set_xticklabels([label for label, _ in PANEL_C_RANKINGS.values()])
    ax.set_ylabel("Predicted county risk percentile")
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markersize=np.sqrt(DOT_AREA_PER_CASE * n),
                markerfacecolor=LEGEND_DOT_COLOR,
                markeredgecolor=LEGEND_DOT_EDGE,
                markeredgewidth=DOT_EDGE_WIDTH,
                label=str(n),
            )
            for n in LEGEND_CASES
        ],
        title="Measles\ncases (N)",
        alignment="left",  # the title starts where the entries do
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=20,
        title_fontsize=24,
        labelspacing=1.1,
    )
    layout_swarms(ax, swarms)
    return swarms


def plot_future_scenario_cases(
    future_years,
    plot_scenarios,
    scenario_colors,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    fig,
    ax,
    scenario_labels=None,
    tight_ylim=False,
    violin_width=0.2,
    gap=0.4,
    legend_height=0.8,
    legend_columns=1,
):
    # the main figure's labels, unless the caller passes its own
    if scenario_labels is None:
        scenario_labels = {
            "no_change": "No changes in vaccination",
            "baseline": "Vaccination trends continue",
            "targeted_worsening": "Vaccinations universally decline",
            "universal_worsening": "Vaccinations universally decline by 50% more",
            "targeted_improvement": "Universal 95% coverage by 2030",
            "universal_improvement": "1% improvement year-over-year",
        }

    n_scenarios = len(plot_scenarios)

    # the violins of a year are spread over -gap to +gap around the year
    width = violin_width
    offsets = np.linspace(-gap, gap, n_scenarios)  # type: ignore

    violin_tops = {}
    violin_bottoms = {}
    importation = scenario_tables.importation_for_year(
        importation_samples, importation_count_samples
    )

    vlns = []
    labels = []
    for s_idx, scenario in enumerate(plot_scenarios):
        color = scenario_colors[scenario]
        for y_idx, year in enumerate(future_years):
            x_pos = y_idx + offsets[s_idx]

            raw = all_future_samples[
                (scenario, year)
            ]  # (n_samples, n_counties)

            imp, imp_count = importation(year)
            combined_raw = raw * imp + imp_count
            combined = jnp.sum(combined_raw, axis=1)

            lower = jnp.percentile(combined, 2.5)
            upper = jnp.percentile(combined, 97.5)
            violin_tops[(scenario, year)] = float(upper)
            violin_bottoms[(scenario, year)] = float(lower)

            combined_vln = combined[
                jnp.logical_and(
                    combined >= lower,
                    combined <= upper,
                )
            ]

            vln = ax.violinplot(
                combined_vln,
                positions=[x_pos],
                widths=width,
                showextrema=False,
            )
            for pc in vln["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(0.3)

            ax.errorbar(
                x_pos,
                jnp.median(combined),
                yerr=np.array(
                    [
                        [
                            jnp.median(combined)
                            - jnp.percentile(combined, 25),
                            jnp.percentile(combined, 75)
                            - jnp.median(combined),
                        ]
                    ]
                ).T,
                fmt="o",
                markersize=7,
                ecolor=color,
                color=color,
                capsize=5,
                capthick=2,
            )

        labels.append(scenario_labels[scenario])
        vlns.append(vln)  # type: ignore

    ax.set_ylim(0)
    ax.legend(
        handles=[
            vlns[0]["bodies"][0],
            vlns[1]["bodies"][0],
            vlns[2]["bodies"][0],
            vlns[3]["bodies"][0],
        ],
        labels=labels,
        loc=(0.02, legend_height),
        edgecolor="black",
        ncol=legend_columns,
    )
    ax.set_xticks(range(len(future_years)))
    ax.set_xticklabels(future_years)
    ax.set_xlabel("Year")
    ax.set_ylabel("Projected cases (N)")
    ax.set_yscale("log")
    if not tight_ylim:
        ax.set_ylim(50, None)
    else:
        # from the log tick (1, 2, ... 9 x a power of ten) just below the
        # lowest violin to the one just above the highest
        low, high = min(violin_bottoms.values()), max(violin_tops.values())
        ax.set_ylim(*tight_log_limits(low, high))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))


def risk_class_values(percentiles):
    """The value that colours each county of a risk-percentile map: the middle
    of its class (10, 30, 50, 70 or 90), the classes being counts of counties
    (outbreak_size.flag_discordance.risk_classes: the highest 20% of the n
    counties with a percentile, then the next 20%, and so on), so the top
    class is the set of counties the flags mark. A county with no percentile
    stays NaN (grey). The classes differ from the edges of the percentile
    (20, 40, 60, 80) by at most one county at each boundary."""
    percentiles = np.asarray(percentiles, dtype=float)
    values = np.full(len(percentiles), np.nan)
    known = ~np.isnan(percentiles)
    values[known] = 10 + 20 * risk_classes(percentiles[known])
    return values


def percentile_class_notes(rank, expected_cases):
    """
    For the five classes of a risk-percentile map (bottom 20% ... top 20%), the
    range of the expected cases per county in each class, as the lines under the
    labels of the colour bar. `rank` is the risk percentile (0 to 100) of every
    county and `expected_cases` its expected cases (the mean over the draws); the
    classes are those of the map (risk_class_values: counts of counties) and the
    class limits are the smallest expected cases of the next class.
    """
    expected_cases = np.asarray(expected_cases, dtype=float)
    classes = risk_classes(rank)
    limits = [expected_cases[classes == k].min() for k in range(1, 5)]
    notes = (
        [f"<{limits[0]:.1f}"]
        + [f"{a:.1f}–{b:.1f}" for a, b in zip(limits[:-1], limits[1:])]
        + [f"≥{limits[-1]:.1f}"]
    )
    return notes


def map_fips_code_data(
    fips,
    vals,
    fig,
    ax,
    cbar_label,
    cbar_type,
    point_data=None,
    percentile_notes=None,
    cbar_inset=False,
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
        if cbar_type == "percentile_risk":
            # the classes of the map are counts of counties (risk_class_values)
            vals = risk_class_values(vals)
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

    # geopandas cannot plot an empty frame (every county may have a value)
    if bool(no_data_mask.any()):
        counties_with_data[no_data_mask].plot(
            ax=ax, color="lightgrey", linewidth=0.3, edgecolor="grey"
        )

    if cbar_type == "risk":
        norm = mcolors.Normalize(vmin=0, vmax=2300)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "custom", ["#67000d", "#fee0d2"], N=256
        )
    if cbar_type == "percentile_risk":
        norm = mcolors.Normalize(vmin=0, vmax=100)
        breakpoints = [-1, 20, 40, 60, 80, 101]
        cmap = plt.get_cmap("Reds")
        cmap = mcolors.ListedColormap(
            [
                "#fcbba1",
                "#fc9272",
                "#fb6a4a",
                "#de2d26",
                "#a50f15",
            ]
        )

        # cmap = mcolors.ListedColormap(
        #     [cmap(i) for i in np.linspace(0.3, 1.0, 5)]
        # )
    elif cbar_type == "probability":
        norm = mcolors.LogNorm(vmin=counties_with_data["value"].min(), vmax=1)  # type: ignore
        breakpoints = [-1, 0.2, 0.4, 0.6, 0.8, 1.01]
        cmap = plt.get_cmap("Blues")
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
    elif cbar_type == "count_buckets":
        norm = mcolors.BoundaryNorm(
            boundaries=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], ncolors=5
        )
        cmap = mcolors.ListedColormap(
            ["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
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
        if cbar_inset:
            # a bar under the map, its label at one height under both maps
            cbar = fig.colorbar(
                sm,
                cax=ax.inset_axes([0.15, -0.09, 0.7, 0.04]),
                extend="neither",
                orientation="horizontal",
            )
            ax.text(
                0.5,
                -0.56,
                cbar_label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=34,
            )
            tick_size = 32
        else:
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
            tick_size = 24

        if cbar_type == "exemptions":
            # midpoint of each bucket (the bar spaces buckets evenly and
            # interpolates within them), so every label is centered on its
            # color block
            cbar.set_ticks([0.75, 3.75, 7.5, 12.5, 17.5, 60])
            cbar.set_ticklabels(
                ["< 2.5%", "2.5%-5%", "5%-10%", "10%-15%", "15%-20%", "≥20%"]
            )
            cbar.ax.tick_params(labelsize=tick_size, rotation=-60, length=0)
        if cbar_type == "percentile_risk":
            cbar.set_ticks([20, 40, 60, 80, 100])
            labels = ["Bottom 20%", "20%-40%", "40%-60%", "60%-80%", "Top 20%"]
            if percentile_notes is not None:
                labels = [
                    f"{label}\n{note}"
                    for label, note in zip(labels, percentile_notes)
                ]
            cbar.set_ticklabels(labels)
            cbar.ax.tick_params(labelsize=tick_size, rotation=-60, length=0)
        if cbar_type == "probability":
            cbar.set_ticks([1e-4, 0.001, 0.01, 0.1, 1.0])
            cbar.set_ticklabels(["0.0001", "0.001", "0.01", "0.1", "1.0"])
            cbar.ax.tick_params(labelsize=tick_size, rotation=-60, length=0)

        if cbar_type == "count_buckets":
            cbar.set_ticks([0, 1, 2, 3, 4])
            cbar.set_ticklabels(["<1", "1–9", "10–49", "50–99", "≥100"])
            cbar.ax.tick_params(labelsize=24, rotation=0, length=0)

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

    if cbar_inset:
        ax.set_anchor("N")  # the map hugs the top of its cell
    ax.set_axis_off()
    return fig, ax


def create_supplemental_future_projections_figure(
    future_years,
    scenarios,
    scenario_colors,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    output_path,
):
    """
    Create a standalone figure showing alternative future projection scenarios.

    Parameters
    ----------
    future_years : list
        Years to plot (e.g., [2027, 2028, 2029, 2030])
    scenarios : list
        Scenario names to include in the plot
    scenario_colors : dict
        Mapping of scenario names to colors
    all_future_samples : dict
        Dictionary with (scenario, year) keys containing sample arrays
    importation_samples : array or function of the year
        Importation probability samples, or a function of the year returning
        the probability that each county is seeded and its expected imports
        (outbreak_size.future_seeding.FutureSeeding)
    importation_count_samples : array or None
        Importation count samples (None when `importation_samples` is a
        function of the year)
    output_path : str
        Path to save the figure (without extension)
    """
    # Create figure with single subplot
    fig, ax = plt.subplots(1, 1, figsize=(15, 7.5))

    # Apply standard styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    ax.tick_params(axis="x", direction="out")
    ax.tick_params(axis="y", direction="out")
    for spine in ax.spines.values():
        spine.set_position(("outward", 5))
    ax.set_axisbelow(True)

    # Plot the scenarios
    plot_future_scenario_cases(
        future_years=future_years,
        plot_scenarios=scenarios,
        scenario_colors=scenario_colors,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples,
        importation_count_samples=importation_count_samples,
        fig=fig,
        ax=ax,
        # supplemental figure: label the scenarios as the tables do
        scenario_labels=VACCINATION_SCENARIO_LABELS,
    )

    fig.tight_layout()

    # Save in both formats
    fig.savefig(
        f"{output_path}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        f"{output_path}.pdf",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Supplemental figure saved to {output_path}.png and {output_path}.pdf"
    )


def plot_excess_cases_vs_no_change(
    future_years,
    plot_scenarios,
    scenario_colors,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    fig,
    ax,
):
    """
    Plot excess cases relative to 'no_change' scenario using paired sample differences.

    Positive values indicate more cases than no_change scenario.
    Negative values indicate fewer cases than no_change scenario.
    """
    scenario_labels = {
        scenario: VACCINATION_SCENARIO_LABELS[scenario]
        for scenario in [
            "baseline",
            "targeted_worsening",
            "universal_worsening",
            "targeted_improvement",
            "universal_improvement",
        ]
    }

    importation = scenario_tables.importation_for_year(
        importation_samples, importation_count_samples
    )

    # Remove 'no_change' from plot_scenarios if it's there
    plot_scenarios = [s for s in plot_scenarios if s != "no_change"]
    n_scenarios = len(plot_scenarios)

    width = 0.2
    gap = 0.4
    offsets = np.linspace(-gap, gap, n_scenarios)

    vlns = []
    labels = []

    for s_idx, scenario in enumerate(plot_scenarios):
        color = scenario_colors[scenario]

        for y_idx, year in enumerate(future_years):
            x_pos = y_idx + offsets[s_idx]

            # Get scenario samples
            raw_scenario = all_future_samples[(scenario, year)]

            imp, imp_count = importation(year)
            combined_scenario = raw_scenario * imp + imp_count
            total_scenario = jnp.sum(combined_scenario, axis=1)

            # Get no_change samples
            raw_no_change = all_future_samples[("no_change", year)]
            combined_no_change = raw_no_change * imp + imp_count
            total_no_change = jnp.sum(combined_no_change, axis=1)

            # Calculate paired difference (excess cases)
            excess = total_scenario - total_no_change

            lower = jnp.percentile(excess, 2.5)
            upper = jnp.percentile(excess, 97.5)

            excess_vln = excess[
                jnp.logical_and(
                    excess >= lower,
                    excess <= upper,
                )
            ]

            vln = ax.violinplot(
                excess_vln,
                positions=[x_pos],
                widths=width,
                showextrema=False,
            )
            for pc in vln["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor(color)
                pc.set_alpha(0.3)

            ax.errorbar(
                x_pos,
                jnp.median(excess),
                yerr=np.array(
                    [
                        [
                            jnp.median(excess) - jnp.percentile(excess, 25),
                            jnp.percentile(excess, 75) - jnp.median(excess),
                        ]
                    ]
                ).T,
                fmt="o",
                markersize=7,
                ecolor=color,
                color=color,
                capsize=5,
                capthick=2,
            )

        labels.append(scenario_labels[scenario])
        vlns.append(vln)  # type: ignore

    # Add horizontal line at zero
    ax.axhline(y=0, color="black", linestyle="--", linewidth=1.5, alpha=0.7)

    ax.legend(
        handles=[
            vlns[0]["bodies"][0],
            vlns[1]["bodies"][0],
            vlns[2]["bodies"][0],
            vlns[3]["bodies"][0],
        ],
        labels=labels,
        loc="best",
        edgecolor="black",
    )

    ax.set_xticks(range(len(future_years)))
    ax.set_xticklabels(future_years)
    ax.set_xlabel("Year")
    ax.set_ylabel("Excess cases vs. no change scenario (N)")
    ax.set_yscale("symlog", linthresh=100)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))


def create_supplemental_excess_cases_figure(
    future_years,
    scenarios,
    scenario_colors,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    output_path,
):
    """
    Create a supplemental figure showing excess cases relative to no_change scenario.

    Parameters
    ----------
    future_years : list
        Years to plot (e.g., [2027, 2028, 2029, 2030])
    scenarios : list
        Scenario names to compare against no_change (should not include 'no_change')
    scenario_colors : dict
        Mapping of scenario names to colors
    all_future_samples : dict
        Dictionary with (scenario, year) keys containing sample arrays
    importation_samples : array or function of the year
        Importation probability samples, or a function of the year returning
        the probability that each county is seeded and its expected imports
        (outbreak_size.future_seeding.FutureSeeding)
    importation_count_samples : array or None
        Importation count samples (None when `importation_samples` is a
        function of the year)
    output_path : str
        Path to save the figure (without extension)
    """
    # Verify no_change is in all_future_samples
    if not any(k[0] == "no_change" for k in all_future_samples.keys()):
        raise ValueError(
            "all_future_samples must contain 'no_change' scenario"
        )

    # Create figure with single subplot
    fig, ax = plt.subplots(1, 1, figsize=(15, 7.5))

    # Apply standard styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    ax.tick_params(axis="x", direction="out")
    ax.tick_params(axis="y", direction="out")
    for spine in ax.spines.values():
        spine.set_position(("outward", 5))
    ax.set_axisbelow(True)

    # Plot the excess cases
    plot_excess_cases_vs_no_change(
        future_years=future_years,
        plot_scenarios=scenarios,
        scenario_colors=scenario_colors,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples,
        importation_count_samples=importation_count_samples,
        fig=fig,
        ax=ax,
    )

    fig.tight_layout()

    # Save in both formats
    fig.savefig(
        f"{output_path}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        f"{output_path}.pdf",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Supplemental excess cases figure saved to {output_path}.png and {output_path}.pdf"
    )


def create_vaccination_scenario_effects_table(
    vaccination_scenarios,
    future_years,
    future_base_df,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    import_probability_samples,
    output_path,
):
    """
    Create a table with risk percentiles for each vaccination scenario by
    county and year (one row per county, year and scenario) and save it.

    Parameters
    ----------
    vaccination_scenarios : list
        List of scenario names
    future_years : list
        List of years to process
    future_base_df : pl.DataFrame
        DataFrame with fips, state, county, pop columns
    all_future_samples : dict
        Dictionary with (scenario, year) keys containing sample arrays (n_samples, n_counties)
    importation_samples : jnp.ndarray or function of the year
        Importation probability samples (n_samples, n_counties), or a function
        of the year returning the probability that each county is seeded and
        its expected imports (outbreak_size.future_seeding.FutureSeeding):
        the cases of the table are made with them
    importation_count_samples : jnp.ndarray or None
        Importation count samples (n_samples, n_counties); None when
        `importation_samples` is a function of the year
    import_probability_samples : np.ndarray
        The probability of at least one international import of each county
        (n_samples, n_counties), the importation columns of the table
        (FutureSeeding.import_probability)
    output_path : str
        Path to save CSV
    """
    results_df = scenario_tables.vaccination_scenario_effects(
        vaccination_scenarios,
        future_years,
        future_base_df,
        all_future_samples,
        importation_samples,
        importation_count_samples,
        import_probability_samples,
        VACCINATION_SCENARIO_LABELS,
    )
    results_df.write_csv(output_path)
    print(f"\nVaccination scenario effects table saved to {output_path}")
    print(f"Total rows: {len(results_df)}")

    return results_df


def create_state_vaccination_scenario_effects_table(
    vaccination_scenarios,
    future_years,
    future_base_df,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    import_probability_samples,
    output_path,
):
    """
    Create state-level vaccination scenario effects table (one row per state,
    year and scenario) and save it. The parameters are those of
    create_vaccination_scenario_effects_table.
    """
    results_df = scenario_tables.state_vaccination_scenario_effects(
        vaccination_scenarios,
        future_years,
        future_base_df,
        all_future_samples,
        importation_samples,
        importation_count_samples,
        import_probability_samples,
        VACCINATION_SCENARIO_LABELS,
    )
    results_df.write_csv(output_path)
    print(
        f"\nState-level vaccination scenario effects table saved to {output_path}"
    )
    print(f"Total rows: {len(results_df)}")

    return results_df


# --- the case-concentration curves of simulated worlds (version 2) ------------
# Every curve ranks the places by the very cases it adds up: the observed cases
# by themselves, and each simulated world (a draw of the model, seeded as the
# projections are: future_seeding.draw_seeding) by its own cases. So the x
# axis is "the top x% of the counties, each ranked by its own cases", not a
# risk percentile, and there are no rankings by a model or a comparator (the
# discordance figure has those).
# 1,000 worlds: every WORLD_STEP-th of the 8,000 draws
WORLD_STEP = 8
# the single worlds drawn faintly in the panels of 2026
SINGLE_WORLDS = 20
# the streams of the random draws (with the seed) of the seeding of the worlds
# of the validation years, of 2026 and of the scenarios
VALIDATION_WORLDS_STREAM, LATER_WORLDS_STREAM = 59, 53
SCENARIO_WORLDS_STREAM = 41
# the x axis of the rows 1 and 3 is logarithmic from this percentage of the
# counties: the worlds hold most of their cases in a few counties
LOG_X_START = 0.1
WORLD_MODELS = {
    STATISTICAL: STATISTICAL_COLOR,
    MECHANISTIC: MECHANISTIC_COLOR,
}


def validation_year_worlds(year, observed, import_df, headline):
    """The curves of the simulated worlds of a validation year, from the
    draws of the headline models trained on the years before it, seeded by the
    importation model of script 08 as it is (the probability that each place
    is seeded and its expected imports), and the observed curves of the year:
    {"worlds": {model: {"all", "outbreak"}}, "imports": the worlds of the
    imports alone, "observed": {"all", "outbreak"}}."""
    places, keep = validation_year_rows(
        year, output_dir, import_df, observed, list(COVARIATES)
    )
    design = headline.statistical
    size_statistical = np.asarray(
        keep_rows(
            load_samples(
                os.path.join(
                    output_dir,
                    validation_file_name(
                        training_years(design.start_year, year),
                        design.pooled,
                        design.spatial,
                        design.covariates,
                        GLOBALS_PRIOR_SD,
                    ),
                )
            ),
            keep,
            f"{year} fold draws",
        ),
        dtype=np.float64,
    )[::WORLD_STEP]
    mechanistic_file = load_samples(
        os.path.join(
            output_dir,
            "predictive_final_outbreak_size_predictions_"
            f"{training_years(headline.mechanistic_start_year, year)}.npz",
        )
    )
    size_mechanistic = np.asarray(
        keep_rows(mechanistic_file["cases"], keep, f"{year} mechanistic"),
        dtype=np.float64,
    )[::WORLD_STEP]
    probability = np.vstack(
        list(places["importation_probability_samples"].to_numpy())
    ).T[::WORLD_STEP]
    counts = np.vstack(
        list(places["expected_importations_samples"].to_numpy())
    ).T[::WORLD_STEP]
    seeded, imports = draw_seeding(
        probability,
        counts,
        np.random.default_rng(
            [params["seed"], year, VALIDATION_WORLDS_STREAM]
        ),
    )
    worlds, imports_alone = year_world_curves(
        {STATISTICAL: size_statistical, MECHANISTIC: size_mechanistic},
        seeded,
        imports,
    )
    report_worlds_without_curve(year, worlds)
    return {
        "worlds": worlds,
        "imports": imports_alone,
        "observed": {
            "all": observed_curve(places["cases"].to_numpy()),
            "outbreak": observed_curve(
                places["cases_outbreak"].fill_null(0).to_numpy(),
                kept=places["cases"].fill_null(0).to_numpy() >= 1,
            ),
        },
    }


def report_worlds_without_curve(year, worlds):
    """Print how many simulated worlds of each model have no outbreak curve
    (fewer than two seeded places, or no outbreak cases in them): the band
    leaves them out."""
    for model, curves in worlds.items():
        missing = int(np.isnan(curves["outbreak"][:, 0]).sum())
        print(
            f"{year} {model}: {missing} of {len(curves['outbreak'])} "
            "simulated worlds have no outbreak curve"
        )


def later_year_worlds(
    places,
    size_statistical,
    size_mechanistic,
    mean_mechanistic,
    import_probability,
    expected_imports,
    year,
):
    """The same as validation_year_worlds for a year that is not a validation
    year of the table (2026), from the draws in memory and seeded as panel b
    of the figure is (the places per import at its trend and the imports of
    2025, each with its spread, the places beyond the imports placed by the
    local risk of each model). Both models have the same imports in a world."""
    seeding = make_future_seeding(
        import_probability[::WORLD_STEP],
        expected_imports[::WORLD_STEP],
        data_dir,
        params["future_seeding"],
        params["seed"],
    )
    risk = {
        STATISTICAL: size_statistical.mean(axis=0),
        MECHANISTIC: mean_mechanistic,
    }
    worlds = {}
    for model, size in (
        (STATISTICAL, size_statistical[::WORLD_STEP]),
        (MECHANISTIC, size_mechanistic[::WORLD_STEP]),
    ):
        seeded, imports = draw_seeding(
            *seeding(year, risk=risk[model]),
            np.random.default_rng([params["seed"], year, LATER_WORLDS_STREAM]),
        )
        curves, imports_alone = year_world_curves(
            {model: size}, seeded, imports
        )
        worlds[model] = curves[model]
        report_worlds_without_curve(year, {model: curves[model]})
    return {
        "worlds": worlds,
        "imports": imports_alone,
        "observed": {
            "all": observed_curve(places["cases"].to_numpy()),
            "outbreak": observed_curve(
                places["cases_outbreak"].fill_null(0).to_numpy(),
                kept=places["cases"].fill_null(0).to_numpy() >= 1,
            ),
        },
    }


def world_panel(title, per_year, target, show_worlds=False):
    """The panel of simulated worlds of `target` ("all" or "outbreak") from the
    curves of one or several years (validation_year_worlds): each world's yearly
    curves are averaged with the same weight for every year BEFORE the band is
    taken, and so is the observed curve (the thin lines are the single years).
    The imports alone are a world of the cases with imports only."""
    models, worlds = {}, {}
    for model in WORLD_MODELS:
        curves = average_over_years(
            [year["worlds"][model][target] for year in per_year]
        )
        models[model] = world_band(curves)
        worlds[model] = curves[:SINGLE_WORLDS]
    observed_years = [year["observed"][target] for year in per_year]
    return {
        "title": title,
        "models": models,
        "worlds": worlds if show_worlds else None,
        "imports": (
            world_band(average_over_years([y["imports"] for y in per_year]))
            if target == "all"
            else None
        ),
        "observed": np.mean(observed_years, axis=0),
        "observed_years": observed_years if len(per_year) > 1 else None,
    }


def scenario_world_curves(all_future_samples, seeding, scenarios):
    """{scenario: {"2027", "2030", "cumulative": (median, lower, upper)}}: the
    simulated futures of each scenario (the draws seeded as the projections
    are, one world per 8th draw), each ranked by its own cases, the cumulative
    panel the cases of 2027-2030 added within each world."""
    rng = np.random.default_rng([params["seed"], SCENARIO_WORLDS_STREAM])
    totals = {scenario: 0 for scenario in scenarios}
    curves = {scenario: {} for scenario in scenarios}
    for year in (2027, 2028, 2029, 2030):
        probability, counts = seeding(year)
        probability, counts = probability[::WORLD_STEP], counts[::WORLD_STEP]
        for scenario in scenarios:
            size = np.asarray(
                all_future_samples[(scenario, year)], dtype=np.float64
            )[::WORLD_STEP]
            seeded, imports = draw_seeding(probability, counts, rng)
            _, cases = world_cases(size, seeded, imports)
            totals[scenario] = totals[scenario] + cases
            if year in (2027, 2030):
                curves[scenario][str(year)] = world_band(
                    self_ranked_curves(cases)
                )
    for scenario in scenarios:
        curves[scenario]["cumulative"] = world_band(
            self_ranked_curves(totals[scenario])
        )
    return curves


def plot_world_panel(ax, panel: dict, log_x):
    """One validation panel of simulated worlds on `ax` (see world_panel):
    the observed cases (black dashed, the single years thin), the simulated
    worlds of the two models (median, 95% band, the single worlds faint when
    the panel has them) and the imports alone. The y axis is the % of the cases
    in the top x% of the places."""
    x = GRID if not log_x else GRID[GRID >= LOG_X_START]

    def draw(curve):
        return top_share(curve)[-len(x) :] if log_x else top_share(curve)

    def draw_band(color, width, median, lower, upper):
        ax.fill_between(
            x, draw(upper), draw(lower), color=color, alpha=0.18, linewidth=0
        )
        ax.plot(x, draw(median), color=color, linewidth=width)

    for curve in panel["observed_years"] or []:
        ax.plot(
            x, draw(curve), color="black", linewidth=0.8, alpha=0.25,
            linestyle="--",
        )  # fmt: skip
    for model, color in WORLD_MODELS.items():
        for world in (panel["worlds"] or {}).get(model, []):
            ax.plot(x, draw(world), color=color, linewidth=0.8, alpha=0.2)
        draw_band(color, 3, *panel["models"][model])
    if panel["imports"] is not None:
        draw_band(IMPORTS_COLOR, 2.5, *panel["imports"])
    ax.plot(
        x,
        draw(panel["observed"]),
        color="black",
        linestyle="--",
        linewidth=3.2,
    )
    ax.set_title(panel["title"])
    ax.set_ylim(0, 100)
    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(LOG_X_START, 100)
        ticks = [t for t in (0.1, 1, 10, 100) if t >= LOG_X_START]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))


def world_legend(ax, with_imports):
    handles = [
        Line2D([], [], color="black", linestyle="--", linewidth=3.2, label="Observed cases"),
        *[
            Line2D(
                [], [], color=color, linewidth=3,
                label=f"{model.split()[0]} model, simulated worlds",
            )
            for model, color in WORLD_MODELS.items()
        ],
    ]  # fmt: skip
    if with_imports:
        handles.append(
            Line2D(
                [], [], color=IMPORTS_COLOR, linewidth=2.5,
                label="Imports alone, simulated worlds",
            )
        )  # fmt: skip
    ax.legend(
        handles=handles, loc="lower right", edgecolor="black", fontsize=18
    )


def plot_case_concentration_worlds(
    validation_panels,
    outbreak_panels,
    scenario_curves,
    scenario_colors,
    output_path,
    log_rows=(True, False, True),
):
    """
    The case-concentration figure of simulated worlds, in three rows (see the
    block above): row 1 the cases with imports among all the counties, row 2
    the outbreak cases among the introductions (the observed counties with a
    case, the seeded counties of a world, those without outbreak cases
    included), row 3 the
    scenarios of 2027, 2030 and 2027-2030 (the median simulated future of each
    with its 95% band). `validation_panels` and `outbreak_panels`
    are the two world_panels of the row (2022-2025 and 2026); `scenario_curves`
    is scenario_world_curves. `log_rows` says which rows have a logarithmic x
    axis (the outbreak row ranks about 200 counties, so a log axis only adds
    a flat stretch below one county).
    """
    scenario_labels = {
        scenario: VACCINATION_SCENARIO_LABELS[scenario]
        for scenario in scenario_curves
    }
    fig = plt.figure(figsize=(24, 24))
    grid = fig.add_gridspec(3, 6)
    top = [fig.add_subplot(grid[0, 0:3]), fig.add_subplot(grid[0, 3:6])]
    middle = [fig.add_subplot(grid[1, 0:3]), fig.add_subplot(grid[1, 3:6])]
    bottom = [fig.add_subplot(grid[2, i : i + 2]) for i in (0, 2, 4)]
    rows = (top, middle, bottom)
    for row in rows:
        for ax in row[1:]:
            ax.sharey(row[0])
        for ax in row:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", direction="out")
            for spine in ax.spines.values():
                spine.set_position(("outward", 5))
            ax.set_axisbelow(True)
        for ax in row[1:]:
            plt.setp(ax.get_yticklabels(), visible=False)
    for row, panels, log_x in (
        (top, validation_panels, log_rows[0]),
        (middle, outbreak_panels, log_rows[1]),
    ):
        for ax, panel in zip(row, panels):
            plot_world_panel(ax, panel, log_x)
        world_legend(row[0], with_imports=row is top)
    top[0].set_ylabel("% of cases")
    middle[0].set_ylabel("% of outbreak cases")
    for ax in [*top, *middle]:
        ax.set_xlabel("Top % of counties")

    x = GRID[GRID >= LOG_X_START] if log_rows[2] else GRID
    for ax, (key, title) in zip(
        bottom,
        (
            ("2027", "2027"),
            ("2030", "2030"),
            ("cumulative", "Cumulative 2027-2030"),
        ),
    ):
        for scenario, by_panel in scenario_curves.items():
            median, lower, upper = by_panel[key]
            color = scenario_colors[scenario]
            cut = lambda c: top_share(c)[-len(x) :]
            ax.fill_between(
                x,
                cut(upper),
                cut(lower),
                color=color,
                alpha=0.13,
                linewidth=0,
            )
            ax.plot(
                x, cut(median), color=color, linewidth=2.6,
                label=scenario_labels[scenario],
            )  # fmt: skip
        ax.set_title(title)
        ax.set_ylim(0, 100)
        if log_rows[2]:
            ax.set_xscale("log")
            ax.set_xlim(LOG_X_START, 100)
            ticks = [t for t in (0.1, 1, 10, 100) if t >= LOG_X_START]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.minorticks_off()
        else:
            ax.set_xlim(0, 100)
        ax.set_xlabel("Top % of counties")
    bottom[0].set_ylabel("% of cases")
    handles, _ = bottom[0].get_legend_handles_labels()
    bottom[0].legend(
        handles=handles, loc="lower right", edgecolor="black", fontsize=18
    )
    for ax, letter in zip([*top, *middle, *bottom], "abcdefg"):
        panel_letter(ax, letter, x=-0.18, y=1.12)

    fig.tight_layout()
    fig.savefig(f"{output_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_path}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Supplemental case-concentration figure of simulated worlds saved "
        f"to {output_path}.png and {output_path}.pdf"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only-concentration",
        action="store_true",
        help="stop after the case-concentration figure of simulated worlds: "
        "panel a is not drawn (it needs the headline table of 2026), and the "
        "main figure and the supplemental figures and tables after it are "
        "not written",
    )
    args = parser.parse_args()

    # the inputs that only the 2026 panels read: stop here, before the large
    # files are loaded, if one is missing, and say which script makes it
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    design = headline.statistical
    HEADLINE_MODEL = design.name
    MECHANISTIC_MODEL = headline.mechanistic
    fold_years = training_years(design.start_year, LATER_YEAR)
    fold_file = os.path.join(
        output_dir,
        validation_file_name(
            fold_years,
            design.pooled,
            design.spatial,
            design.covariates,
            GLOBALS_PRIOR_SD,
        ),
    )
    mechanistic_fold_years = training_years(
        headline.mechanistic_start_year, LATER_YEAR
    )
    mechanistic_fold_file = os.path.join(
        output_dir,
        "predictive_final_outbreak_size_predictions_"
        f"{mechanistic_fold_years}.npz",
    )
    with_2026 = "00_explore_data.py and 01_assemble_analysis_dataset.py"
    inputs_2026 = {
        HEADLINE_2026_TABLE: "table_headline_2026_validation.py",
        fold_file: "06_rolling_validation.py --headline-2026",
        mechanistic_fold_file: "06_rolling_validation.py --headline-2026",
        os.path.join(data_dir, "analysis_dataset_with_2026.csv"): with_2026,
        os.path.join(data_dir, "missing_counties_with_2026.csv"): with_2026,
    }
    if args.only_concentration:
        # panel a (the headline table of 2026) is not drawn
        del inputs_2026[HEADLINE_2026_TABLE]
    absent = {p: by for p, by in inputs_2026.items() if not os.path.exists(p)}
    if absent:
        raise FileNotFoundError(
            "the panels of 2026 need files that are not there yet:\n"
            + "\n".join(f"  {p} (made by {by})" for p, by in absent.items())
        )

    # panels: a (risk percentiles of 2026), b (simulated worlds of 2026), c
    # (performance), d and e (maps), f (scenarios)
    fig = plt.figure()
    rows = rows_grid(fig, FIGURE_ROWS)
    top_row = rows[0].subgridspec(
        1, 2, width_ratios=[1.45, 1], wspace=TOP_ROW_WSPACE
    )
    map_row = rows[4].subgridspec(1, 2, wspace=0.0)
    ax_a = fig.add_subplot(top_row[0])
    ax_b = fig.add_subplot(top_row[1])
    ax_c = fig.add_subplot(rows[2])
    ax_d = fig.add_subplot(map_row[0])
    ax_e = fig.add_subplot(map_row[1])
    ax_f = fig.add_subplot(rows[6])

    for temp in [ax_a, ax_b, ax_c, ax_d, ax_e, ax_f]:
        temp.spines["top"].set_visible(False)
        temp.spines["right"].set_visible(False)
        temp.get_xaxis().tick_bottom()
        temp.get_yaxis().tick_left()
        temp.tick_params(axis="x", direction="out")
        temp.tick_params(axis="y", direction="out")
        for spine in temp.spines.values():
            spine.set_position(("outward", 5))
        temp.set_axisbelow(True)

    # panel c: the performance of the two models and the two comparators in S1
    # (the earlier years) and in the later year (the headline table of that
    # year); not drawn when only the case-concentration figure is wanted
    if not args.only_concentration:
        s1 = pl.read_csv(
            os.path.join(
                fig_dir,
                "supplemental_data_s1_county_level_prediction_scoring.csv",
            )
        )
        headline_2026 = pl.read_csv(
            HEADLINE_2026_TABLE,
            schema_overrides={"Evaluation year": pl.String},
        ).filter(pl.col("Evaluation year") == str(LATER_YEAR))
        s1_2026 = pl.read_csv(
            os.path.join(
                fig_dir,
                "supplemental_data_s1_county_level_prediction_scoring.csv",
            ),
            schema_overrides={"Evaluation year": pl.String},
        ).filter(pl.col("Evaluation year") == str(LATER_YEAR))
        # S1 repeats the rows of 2026 of the headline table; a stale S1
        # (append_window_to_s1.py not rerun after the table) must stop the figure
        keys = ["Model", "Condition"]
        shared = [c for c in headline_2026.columns if c in s1_2026.columns]
        if (
            not headline_2026.sort(keys)
            .select(shared)
            .equals(s1_2026.sort(keys).select(shared))
        ):
            raise ValueError(
                "S1's rows of 2026 differ from table_headline_2026_validation.py's;"
                " rerun analysis/append_window_to_s1.py"
            )
        performance = performance_values(
            s1,
            pl.read_csv(HEADLINE_2026_TABLE),
            {
                "Statistical": HEADLINE_MODEL,
                "Mechanistic": MECHANISTIC_MODEL,
                "Vaccine coverage only": COVERAGE_RANK_MODEL_NAME,
                "Prior cases": PRIOR_CASES_MODEL_NAME,
            },
            PERFORMANCE_LEVEL,
            EARLIER_WINDOW,
            LATER_YEAR,
        )
        plot_performance_bars_all_cases(
            ax_c, performance, EARLIER_WINDOW, str(LATER_YEAR)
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
    # --- panels a and b: 2026 so far. The headline model and the mechanistic
    # model, each trained on its own window up to 2025, against the cases of 2026 (the place-level case data run to September)
    analysis_2026 = observed_county_years(
        pl.read_csv(
            os.path.join(data_dir, "analysis_dataset_with_2026.csv"),
            schema_overrides={"fips": pl.String},
        ),
        pl.read_csv(
            os.path.join(data_dir, "missing_counties_with_2026.csv"),
            schema_overrides={"fips": pl.String},
        ),
    )
    places_2026, keep_2026 = validation_year_rows(
        LATER_YEAR,
        output_dir,
        import_df,
        analysis_2026,
        list(COVARIATES),
    )
    observed_2026 = int(
        analysis_2026.filter(pl.col("year") == LATER_YEAR)["cases"].sum()
    )
    print(
        f"{LATER_YEAR}: {places_2026.height} places; cases of the places "
        f"{int(places_2026['cases'].sum())}, cases of the files {observed_2026}"
    )

    # the outbreak size draws of the places (the rows of the 2026 projection
    # dataset without the twins and the region members)
    fold_samples = load_samples(fold_file)
    size_statistical = np.asarray(
        keep_rows(fold_samples, keep_2026, "2026 fold draws"), dtype=np.float64
    )
    mechanistic_file = load_samples(mechanistic_fold_file)
    size_mechanistic = np.asarray(
        keep_rows(
            mechanistic_file["cases"], keep_2026, "2026 mechanistic draws"
        ),
        dtype=np.float64,
    )
    coverage_2026 = np.asarray(
        keep_rows(mechanistic_file["coverage"], keep_2026, "2026 coverage")[0],
        dtype=float,
    )
    # the mechanistic model's mean (its mu), the risk that places the seeds beyond
    # the imports, as in the tables of 2026 (table_headline_2026_validation.py)
    mean_mechanistic = np.asarray(
        keep_rows(
            mechanistic_file["mean"], keep_2026, "2026 mechanistic mean"
        )[0],
        dtype=float,
    )
    expected_imports = np.vstack(
        list(places_2026["expected_importations_samples"].to_numpy())
    ).T
    import_probability = np.vstack(
        list(places_2026["importation_probability_samples"].to_numpy())
    ).T
    assert (
        size_statistical.shape
        == size_mechanistic.shape
        == expected_imports.shape
    ), "the draws of the 2026 places do not line up"

    # the seeding of 2026 (the places with cases per import and the
    # imports of 2025, each with its spread, as the projections of panel f; the
    # levels of a year are a draw's own, the same for both models). The places
    # beyond the imports are placed by the local risk of each model, the
    # outbreak size it predicts for the place
    seeding_2026 = make_future_seeding(
        import_probability,
        expected_imports,
        data_dir,
        params["future_seeding"],
        params["seed"],
    )
    risk_2026 = {
        "Statistical": size_statistical.mean(axis=0),
        "Mechanistic": mean_mechanistic,
    }
    seeds_2026 = {}
    for name, risk in risk_2026.items():
        seeds_2026[name] = seeding_2026(LATER_YEAR, risk=risk)
        print(f"{name}: {seeding_2026.describe(LATER_YEAR, risk=risk)}")
    totals = {}
    for name, size in (
        ("Statistical", size_statistical),
        ("Mechanistic", size_mechanistic),
    ):
        rng = np.random.default_rng([params["seed"], LATER_YEAR, 3])
        probability_2026, imports_2026 = seeds_2026[name]
        totals[name] = seeded_total_draws(
            size, probability_2026, imports_2026, rng
        )
    for name, draws in totals.items():
        lower, median, upper = np.percentile(draws, [2.5, 50, 97.5])
        print(
            f"{LATER_YEAR} cases, {name}: median {median:,.0f}, mean {draws.mean():,.0f}, 95% interval "
            f"[{lower:,.0f}, {upper:,.0f}]; observed (national) "
            f"{NATIONAL_CASES_2026:,} "
            f"({100 * (draws <= NATIONAL_CASES_2026).mean():.1f}th percentile)"
        )

    # panel a: the rank of every place against its cases of 2026 so far, by
    # the expected cases of the seeding above (each model's own)
    probability_statistical, imports_statistical = seeds_2026["Statistical"]
    probability_mechanistic, imports_mechanistic = seeds_2026["Mechanistic"]
    percentiles_2026 = {
        "Statistical": risk_percentile(
            size_statistical * probability_statistical + imports_statistical
        ),
        "Mechanistic": risk_percentile(
            size_mechanistic * probability_mechanistic + imports_mechanistic
        ),
        "Vaccine coverage only": percentile_of_scores(-coverage_2026),
    }
    # the prior-cases benchmark of S1 (the cases of each place in 2011-2025);
    # places with the same count are ranked among themselves by the vaccine
    # coverage (lower coverage = higher), a fraction below 1 that never
    # reorders two different counts (the S1 row ranks them as tied)
    case_history = pl.concat(
        [
            pl.read_csv(
                os.path.join(data_dir, name),
                schema_overrides={"fips": pl.String},
            ).select("state", "county", "fips", "year", "cases")
            for name in (
                "analysis_dataset_with_2026.csv",
                "missing_counties_with_2026.csv",
            )
        ]
    ).with_columns(
        place=place_key(pl.col("fips"), pl.col("state"), pl.col("county"))
    )
    prior_cases = prior_cases_score(
        case_history,
        places_2026.select(
            place_key(pl.col("fips"), pl.col("state"), pl.col("county")).alias(
                "place"
            )
        )["place"],
        LATER_YEAR,
    )
    percentiles_2026["Prior cases"] = percentile_of_scores(
        prior_cases + 0.99 * percentiles_2026["Vaccine coverage only"] / 100
    )
    cases_2026 = places_2026["cases"].to_numpy()
    # the share of the cases in the top of a ranking counts the places with the
    # same number of prior cases as tied (a tie that crosses the cutoff is left out); only the
    # dots of the panel are ordered by the vaccine coverage
    percentiles_captured = {
        **percentiles_2026,
        "Prior cases": percentile_of_scores(prior_cases),
    }
    captured_2026 = {
        name: cases_captured(percentile, cases_2026, TOP_CAPTURED)
        for name, percentile in percentiles_captured.items()
    }
    print(
        f"% of the {LATER_YEAR} cases in the top {TOP_CAPTURED}% of the places:",
        {name: round(share, 1) for name, share in captured_2026.items()},
    )
    swarms_a = plot_2026_risk_percentiles(
        ax_a, cases_2026, percentiles_2026, captured_2026
    )
    # the simulated worlds of 2026, for the case-concentration figure (before
    # the draws are deleted)
    worlds_2026 = later_year_worlds(
        places_2026,
        size_statistical,
        size_mechanistic,
        mean_mechanistic,
        import_probability,
        expected_imports,
        LATER_YEAR,
    )
    world_panel_2026 = world_panel(
        f"All cases, {LATER_YEAR}",
        [worlds_2026],
        "all",
        show_worlds=True,
    )
    plot_worlds_2026(ax_b, world_panel_2026)
    del (
        size_statistical,
        size_mechanistic,
        expected_imports,
        import_probability,
    )

    df = pl.read_csv(
        os.path.join(output_dir, "assembled_projection_results.csv"),
        schema_overrides={"fips": pl.String},
    )

    # the counties of the projections: the baseline scenario's 2027 rows (05
    # refuses a scenario that loses a county, so all scenarios share them)
    future_base = pl.read_csv(
        os.path.join(output_dir, "projection_dataset_baseline_2027.csv"),
        schema_overrides={"fips": pl.String},
    )

    # the seeding of the future years: the importation draws of the counties of
    # the projections (the projection rows of the validation year whose
    # importation posterior serves every year after 2025) with the places with
    # cases per import and the imports of 2025 and their spread
    # (outbreak_size.future_seeding); every table and figure below takes the
    # importation draws of a year from it
    seeding = make_future_seeding(
        *future_importation_draws(import_df, future_base),
        data_dir,
        params["future_seeding"],
        params["seed"],
        risk_by_year=baseline_risk_by_year(output_dir, GLOBALS_PRIOR_SD),
    )
    for seeded_year in (2027, 2028, 2029, 2030):
        print(seeding.describe(seeded_year))

    # panel d: the probability of at least one international import in a
    # county (the median over the draws), the imports scaled to those of 2025;
    # the places with cases per import (rho) is not used
    assert df["fips"].to_list() == future_base["fips"].to_list()
    # the same probabilities are the importation columns of the tables S3a and
    # S3b below
    import_probability_scaled = seeding.import_probability()
    map_fips_code_data(
        df["fips"],
        pl.Series(np.median(import_probability_scaled, axis=0)),
        fig,
        ax_d,
        cbar_label="Probability of ≥1 international importation",
        cbar_type="probability",
        point_data=None,
        cbar_inset=True,
    )

    future_years_plot = [2027, 2028, 2029, 2030]
    scenarios_ordered = [
        "no_change",
        "baseline",
        "targeted_worsening",
        "universal_worsening",
        "targeted_improvement",
        "universal_improvement",
    ]
    scenario_colors = {
        "no_change": "#525252",
        "baseline": "#8B4513",
        "targeted_worsening": "#FA2D2D",
        "universal_worsening": "#d94701",
        "targeted_improvement": "#006d2c",
        "universal_improvement": "#41ab5d",
    }

    # the importation draws of each year, as a function of the year
    importation_samples_scaled = seeding
    importation_count_samples_scaled = None

    # the draws of every scenario and year are loaded where they are used, one
    # at a time (together they are 5 GB or more; the figures and tables below
    # need one or two at once)
    all_future_samples = LazyDraws(
        {
            (scenario, future_year): os.path.join(
                output_dir,
                f"risk_projections_{scenario}_{future_year}_globals_prior_sd={GLOBALS_PRIOR_SD}.npz",
            )
            for scenario in scenarios_ordered
            for future_year in future_years_plot
        },
        n_columns=future_base.height,
    )

    # the case-concentration figure of simulated worlds: the validation years
    # (each year's worlds averaged with the same weight), 2026 and the scenarios
    worlds_validation = [
        validation_year_worlds(year, analysis_2026, import_df, headline)
        for year in BEST_MODEL_YEARS
    ]
    plot_case_concentration_worlds(
        validation_panels=[
            world_panel(
                f"All cases, {EARLIER_WINDOW}",
                worlds_validation,
                "all",
            ),
            world_panel_2026,
        ],
        outbreak_panels=[
            world_panel(
                f"Outbreak cases, {EARLIER_WINDOW}",
                worlds_validation,
                "outbreak",
            ),
            world_panel(
                f"Outbreak cases, {LATER_YEAR}",
                [worlds_2026],
                "outbreak",
                show_worlds=True,
            ),
        ],
        scenario_curves=scenario_world_curves(
            all_future_samples,
            seeding,
            [
                "no_change",
                "baseline",
                "targeted_improvement",
                "targeted_worsening",
            ],
        ),
        scenario_colors=scenario_colors,
        output_path=os.path.join(
            fig_dir, "figure_supplemental_case_concentration_worlds"
        ),
    )
    if args.only_concentration:
        raise SystemExit(0)

    plot_scenarios = [
        "targeted_worsening",
        "baseline",
        "no_change",
        "targeted_improvement",
    ]

    plot_future_scenario_cases(
        future_years=future_years_plot,
        plot_scenarios=plot_scenarios,
        scenario_colors=scenario_colors,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples_scaled,
        importation_count_samples=importation_count_samples_scaled,
        fig=fig,
        ax=ax_f,
        tight_ylim=True,
        violin_width=0.14,
        gap=0.28,
        # the legend starts above the tips of the violins of the first years
        legend_height=0.9,
        legend_columns=2,
    )
    # room above the violins for the two-column legend
    ax_f.set_ylim(top=ax_f.get_ylim()[1] * 1.5)

    map_fips_code_data(
        df["fips"],
        df["unconditioned_count_rank"],
        fig,
        ax_e,
        cbar_label="County risk percentile",
        cbar_type="percentile_risk",
        point_data=None,
        cbar_inset=True,
    )

    supplemental_df = df.select(
        ["fips", "state", "county", "unconditioned_count_rank"]
    )
    supplemental_df.write_csv(
        os.path.join(fig_dir, "table_supplemental_model_projections.csv")
    )

    place_panel_letters(fig, (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f))
    # the dots of panel a are spread for the size its axes have now
    layout_swarms(ax_a, swarms_a)
    compress_swarms(swarms_a, MAX_SWARM_SPREAD)
    print(
        "panel a: space between neighbouring columns of dots (points):",
        [round(g, 1) for g in column_clearances(ax_a)],
        "; between the labels of the columns:",
        [round(g, 1) for g in label_gaps(ax_a)],
    )

    fig.savefig(
        os.path.join(fig_dir, "figure_validation_and_risk_projections.png"),
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(fig_dir, "figure_validation_and_risk_projections.pdf"),
        dpi=300,
        bbox_inches="tight",
    )

    # Create supplemental figure showing excess cases vs no_change
    excess_scenarios = [
        "universal_worsening",
        "baseline",
        "targeted_improvement",
        "universal_improvement",
    ]

    create_supplemental_excess_cases_figure(
        future_years=future_years_plot,
        scenarios=excess_scenarios,
        scenario_colors=scenario_colors,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples_scaled,
        importation_count_samples=importation_count_samples_scaled,
        output_path=os.path.join(
            fig_dir, "figure_supplemental_excess_cases_vs_no_change"
        ),
    )

    # Create supplemental figure with alternative scenarios
    alternative_scenarios = [
        "universal_worsening",
        "baseline",
        "no_change",
        "universal_improvement",
    ]

    create_supplemental_future_projections_figure(
        future_years=future_years_plot,
        scenarios=alternative_scenarios,
        scenario_colors=scenario_colors,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples_scaled,
        importation_count_samples=importation_count_samples_scaled,
        output_path=os.path.join(
            fig_dir, "figure_supplemental_future_projections"
        ),
    )

    vaccination_scenario_effects = create_vaccination_scenario_effects_table(
        vaccination_scenarios=scenarios_ordered,
        future_years=future_years_plot,
        future_base_df=future_base,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples_scaled,
        importation_count_samples=importation_count_samples_scaled,
        import_probability_samples=import_probability_scaled,
        output_path=os.path.join(
            fig_dir,
            "supplemental_data_s3a_vaccination_scenario_effects_by_county.csv",
        ),
    )

    state_vaccination_scenario_effects = create_state_vaccination_scenario_effects_table(
        vaccination_scenarios=scenarios_ordered,
        future_years=future_years_plot,
        future_base_df=future_base,
        all_future_samples=all_future_samples,
        importation_samples=importation_samples_scaled,
        importation_count_samples=importation_count_samples_scaled,
        import_probability_samples=import_probability_scaled,
        output_path=os.path.join(
            fig_dir,
            "supplemental_data_s3b_vaccination_scenario_effects_by_state.csv",
        ),
    )
