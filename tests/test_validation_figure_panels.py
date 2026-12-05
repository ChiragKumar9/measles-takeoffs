"""The panels a, b and c of analysis/figure_validation_and_risk_projections.py
(the plotting functions, on synthetic numbers)."""

import importlib.util
import os
import sys

import numpy as np
import polars as pl
import pytest

for module in ("matplotlib", "geopandas", "jax"):
    pytest.importorskip(module)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.container as mcontainer  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from outbreak_size.headline_panels import PERFORMANCE_METRICS  # noqa: E402
from outbreak_size.model_colors import (  # noqa: E402
    MECHANISTIC_COLOR,
    STATISTICAL_COLOR,
)

ROOT = os.path.dirname(os.path.dirname(__file__))
SCRIPT = os.path.join(
    ROOT, "analysis", "figure_validation_and_risk_projections.py"
)


@pytest.fixture(scope="module")
def figure():
    """The script as a module (its main program does not run)."""
    import jax

    cwd, argv = os.getcwd(), sys.argv
    os.chdir(ROOT)  # the script opens params.yml from the working directory
    sys.argv = ["x"]
    x64 = jax.config.jax_enable_x64
    try:
        spec = importlib.util.spec_from_file_location("validation_fig", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
        sys.argv = argv
        jax.config.update("jax_enable_x64", x64)
    return module


def count_error_bars(ax):
    return sum(
        isinstance(c, mcontainer.ErrorbarContainer) for c in ax.containers
    )


def count_violins(ax):
    return sum("PolyCollection" in type(c).__name__ for c in ax.collections)


def performance(later_has_intervals):
    rows = []
    for metric in PERFORMANCE_METRICS:
        for model in ("Statistical", "Mechanistic"):
            for condition in ("All cases", "Outbreak cases"):
                for period in ("2022-2025", "2026"):
                    has = period == "2022-2025" or later_has_intervals
                    rows.append(
                        {
                            "metric": metric,
                            "model": model,
                            "condition": condition,
                            "period": period,
                            "value": 50.0,
                            "lower": 40.0 if has else np.nan,
                            "upper": 60.0 if has else np.nan,
                        }
                    )
    return pl.DataFrame(rows)


def test_each_metric_has_eight_bars_the_models_alternating(figure):
    fig, ax = plt.subplots()
    figure.plot_performance_bars(ax, performance(False), "2022-2025", "2026")
    # an all-cases bar is one patch, an outbreak-case bar two (its hatch and
    # its outline): 4 + 4 * 2 patches in each of the 6 metrics
    assert len(ax.patches) == 6 * (4 + 4 * 2)
    # the bars that fill their patch alternate statistical, mechanistic
    filled = [p for p in ax.patches if p.get_fill()]
    assert len(filled) == 6 * 8
    colors = [
        mcolors.to_hex(p.get_edgecolor())
        for p in ax.patches
        if not p.get_hatch()
    ]
    expected = [
        mcolors.to_hex(c) for c in (STATISTICAL_COLOR, MECHANISTIC_COLOR)
    ]
    # the first metric: all cases, earlier then later period, models alternating
    first = [mcolors.to_hex(p.get_edgecolor()) for p in ax.patches[:4]]
    assert first == expected * 2
    assert len(colors) > 0
    # the bars of the later period are lighter than those of the earlier one
    alphas = [p.get_facecolor()[3] for p in ax.patches[:4]]
    assert alphas[0] > alphas[2] and alphas[1] > alphas[3]
    # the outbreak cases are hatched
    assert sum(1 for p in ax.patches if p.get_hatch()) == 6 * 4
    assert list(ax.get_xticklabels())[0].get_text() == "AUC"
    assert [t.get_text() for t in ax.get_xticklabels()] == list(
        PERFORMANCE_METRICS
    )
    assert ax.get_ylim() == (0, 100)
    plt.close(fig)


def test_the_later_year_is_lighter_in_both_conditions_and_the_hatch_is_sparse(
    figure,
):
    fig, ax = plt.subplots()
    figure.plot_performance_bars(ax, performance(False), "2022-2025", "2026")
    hatched = [p for p in ax.patches if p.get_hatch()]
    # the outbreak-case bars of the first metric: earlier, later, alternating
    # the models; the later year is lighter in the hatch bars too
    first = hatched[:4]
    assert first[0].get_facecolor()[3] > first[2].get_facecolor()[3]
    assert first[1].get_facecolor()[3] > first[3].get_facecolor()[3]
    # one sparse line, translucent black, the same on both shades
    assert {p.get_hatch() for p in hatched} == {"/"}
    assert {tuple(p.get_edgecolor()) for p in hatched} == {(0, 0, 0, 0.4)}
    plt.close(fig)


def test_the_outbreak_bars_are_set_apart_from_the_all_cases_bars(figure):
    fig, ax = plt.subplots()
    figure.plot_performance_bars(ax, performance(False), "2022-2025", "2026")
    centers = [
        p.get_x() + p.get_width() / 2
        for p in ax.patches[: 4 + 4 * 2]
        if p.get_fill()
    ]  # the first metric: 4 all-cases bars then 4 outbreak bars
    steps = np.diff(centers)
    width = figure.BAR_WIDTH
    # bars of a condition touch; the conditions are a gap apart, and the gap
    # between two metrics is larger than twice that gap
    assert steps[:3] == pytest.approx([width] * 3)
    assert steps[4:] == pytest.approx([width] * 3)
    assert steps[3] == pytest.approx(width * (1 + figure.CONDITION_GAP))
    between_metrics = 1 - (centers[-1] - centers[0] + width)
    assert between_metrics >= 2 * figure.CONDITION_GAP * width
    plt.close(fig)


def test_three_boxed_legends_name_the_colour_the_shade_and_the_hatch(figure):
    fig, ax = plt.subplots()
    figure.plot_performance_bars(ax, performance(False), "2022-2025", "2026")
    # the last legend is ax.get_legend(), the others were added as artists
    legends = [*ax.artists, ax.get_legend()]
    assert len(legends) == 3
    assert [x.get_title().get_text() for x in legends] == [
        "Model:",
        "Years:",
        "Cases:",
    ]
    # the titles are at the left of their boxes, and the boxes are drawn
    assert all(x.get_alignment() == "left" for x in legends)
    assert all(x.get_frame_on() for x in legends)
    # the swatches of the cases are the same grey: only the hatch differs
    plain, hatched = legends[2].legend_handles
    assert not plain.get_hatch() and hatched.get_hatch() == "/"
    assert tuple(plain.get_facecolor()) == tuple(hatched.get_facecolor())
    # the periods keep their shades in the legend
    earlier, later = legends[1].legend_handles
    assert earlier.get_facecolor()[3] > later.get_facecolor()[3]
    plt.close(fig)


def test_a_period_without_intervals_has_no_error_bars(figure):
    fig, ax = plt.subplots()
    figure.plot_performance_bars(ax, performance(False), "2022-2025", "2026")
    # one error bar for each bar of the earlier period only
    assert count_error_bars(ax) == 6 * 4
    fig2, ax2 = plt.subplots()
    figure.plot_performance_bars(ax2, performance(True), "2022-2025", "2026")
    assert count_error_bars(ax2) == 6 * 8
    plt.close(fig)
    plt.close(fig2)


def test_a_violin_needs_three_different_values(figure):
    fig, ax = plt.subplots()
    figure.plot_violin(ax, [5.0, 5.0], 0, "k", 0.5)  # no density
    assert count_violins(ax) == 0 and len(ax.collections) == 1  # the median
    figure.plot_violin(ax, np.arange(100.0), 1, "k", 0.5)
    assert count_violins(ax) == 1  # and now a violin
    plt.close(fig)


def test_the_totals_panel_spans_the_ticks_just_outside_its_values(figure):
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)
    statistical = rng.lognormal(7, 0.5, 500)  # 95% from ~400 to ~3,000
    mechanistic = rng.lognormal(6.3, 0.1, 500)
    figure.plot_2026_totals(ax, 2664, statistical, mechanistic)
    shown = [
        np.percentile(v, q)
        for v in (statistical, mechanistic)
        for q in (2.5, 97.5)
    ] + [2664]
    # from the tick (1, 2, ... 9 x a power of ten) below everything shown to
    # the one above it, and a label at each power of ten inside
    bottom, top = ax.get_ylim()
    assert (bottom, top) == figure.tight_log_limits(min(shown), max(shown))
    assert bottom <= min(shown) and top >= max(shown)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["1,000"]
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Observed\n(December)",
        "Statistical",
        "Mechanistic",
    ]
    assert ax.get_yscale() == "log"
    plt.close(fig)


RANKINGS = (
    "Statistical",
    "Mechanistic",
    "Vaccine coverage only",
    "Prior cases",
)


def risk_panel_inputs(places_without_cases=300):
    rng = np.random.default_rng(1)
    cases = np.array([0] * places_without_cases + [3] * 40 + [12] * 8 + [700])
    percentiles = {name: rng.uniform(0, 100, len(cases)) for name in RANKINGS}
    return cases, percentiles


def test_the_risk_panel_has_a_column_of_dots_for_each_ranking(figure):
    cases, percentiles = risk_panel_inputs()
    fig, ax = plt.subplots()
    swarms = figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Statistical",
        "Mechanistic",
        "Vaccine\ncoverage only",
        "Prior\ncases",
    ]
    assert tuple(ax.get_ylim()) == (0, 100)
    assert len(ax.collections) == 4 == len(swarms)
    # the places without a case have no dot
    with_cases = np.sort(cases[cases >= 1])
    for collection, (_, column, heights, areas) in zip(ax.collections, swarms):
        assert len(collection.get_offsets()) == len(with_cases)
        # the area of a dot is its cases; a column is centred on its x
        assert np.array_equal(
            np.sort(collection.get_sizes()),
            figure.DOT_AREA_PER_CASE * with_cases,
        )
        assert abs(np.mean(collection.get_offsets()[:, 0]) - column) < 0.2
    # the heights are the percentiles of the places with cases, not shuffled
    first = ax.collections[0].get_offsets()
    in_order = np.flatnonzero(cases >= 1)
    in_order = in_order[np.argsort(-cases[in_order], kind="stable")]
    assert np.allclose(first[:, 1], percentiles["Statistical"][in_order])
    # the legend is the scale of the dots, in a neutral colour
    legend = ax.get_legend()
    assert legend.get_title().get_text() == "Measles\ncases (N)"
    assert [t.get_text() for t in legend.get_texts()] == [
        "1",
        "10",
        "50",
        "100",
        "500",
    ]
    assert legend.get_alignment() == "left"  # the title is left-aligned
    plt.close(fig)


def test_the_coverage_ranking_of_the_risk_panel_is_not_the_legend_grey(
    figure,
):
    colors = [color for _, color in figure.PANEL_C_RANKINGS.values()]
    assert len(set(colors)) == 4
    legend_grey = np.array(figure.LEGEND_DOT_COLOR[:3])
    for color in colors:
        assert not np.allclose(mcolors.to_rgb(color), legend_grey, atol=0.1)


def test_the_dots_of_the_risk_panel_do_not_overlap(figure):
    cases, percentiles = risk_panel_inputs()
    fig, ax = plt.subplots(figsize=(8, 6))
    swarms = figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    # the same after the axes change size (the layout of the figure)
    fig.set_size_inches(12, 5)
    figure.layout_swarms(ax, swarms)
    box = ax.get_window_extent()
    points = 72 / fig.dpi
    for collection in ax.collections:
        offsets = collection.get_offsets()
        x = (offsets[:, 0] - ax.get_xlim()[0]) / np.diff(ax.get_xlim())[0]
        y = offsets[:, 1] / 100
        position = np.column_stack(
            [x * box.width * points, y * box.height * points]
        )
        radius = np.sqrt(collection.get_sizes() / np.pi)
        delta = position[:, None] - position[None]
        apart = np.hypot(delta[..., 0], delta[..., 1])
        needed = radius[:, None] + radius[None]
        np.fill_diagonal(apart, np.inf)
        assert (apart >= needed - 1e-6).all()
    plt.close(fig)


def test_the_columns_of_the_risk_panel_do_not_run_into_each_other(figure):
    # 60 places with a case at the very top of every ranking: the widest swarm
    rng = np.random.default_rng(2)
    cases = np.concatenate([rng.integers(1, 6, 59), [300]])
    percentiles = {name: rng.uniform(97, 100, len(cases)) for name in RANKINGS}
    # four columns: the axes are as wide as panel a of the figure (12 inches)
    fig, ax = plt.subplots(figsize=(12, 5))
    figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    # space between the columns (more than the gap between two dots)
    assert min(figure.column_clearances(ax)) > 5
    plt.close(fig)


def test_label_gaps_measure_the_space_between_the_labels_of_the_columns(
    figure,
):
    cases, percentiles = risk_panel_inputs()
    gaps = []
    for width in (6, 24):
        fig, ax = plt.subplots(figsize=(width, 5))
        figure.plot_2026_risk_percentiles(ax, cases, percentiles)
        gaps.append(figure.label_gaps(ax))
        plt.close(fig)
    # one gap between each two labels, and wider axes leave more space
    assert all(len(g) == 3 for g in gaps)
    assert all(wide > narrow for wide, narrow in zip(gaps[1], gaps[0]))
    assert min(gaps[1]) > 5


def test_the_dots_of_the_risk_panel_have_an_edge_darker_than_their_face(
    figure,
):
    cases, percentiles = risk_panel_inputs()
    fig, ax = plt.subplots()
    figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    for collection in ax.collections:
        face = collection.get_facecolor()[0][:3]
        edge = collection.get_edgecolor()[0][:3]
        assert not np.allclose(edge, 0)  # not black: it hides a dot of 1 case
        assert (edge <= face).all() and (edge < face).any()
    plt.close(fig)


def test_beeswarm_offsets_toy_case_and_degenerate_input(figure):
    # two dots of radius 1 point at the same height: the second one goes to
    # the first offset (a multiple of half the radius) that clears the sum of
    # the radii (2) and the gap (0.6): 6 half radii = 3 points
    area = np.pi
    offsets = figure.beeswarm_offsets([50, 50], [area, area], 1.0)
    assert offsets[0] == 0
    assert abs(offsets[1]) == pytest.approx(3.0)
    # dots 10 points apart in height need no offset
    assert np.all(figure.beeswarm_offsets([10, 20], [area, area], 1.0) == 0)
    # a year without a place with cases has no dots, and it is not an error
    assert figure.beeswarm_offsets([], [], 1.0).size == 0
    fig, ax = plt.subplots()
    cases, percentiles = risk_panel_inputs(places_without_cases=0)
    figure.plot_2026_risk_percentiles(
        ax, np.zeros(5), {k: v[:5] for k, v in percentiles.items()}
    )
    plt.close(fig)


def test_percentile_class_notes_give_the_expected_cases_of_each_class(
    figure,
):
    percentile_class_notes = figure.percentile_class_notes
    # 10 counties, two per class: expected cases 0.01, 0.05 | 0.2, 0.3 | 0.5, 0.8 | 1.0, 2.0 | 3.0, 5.0
    rank = np.array([5, 15, 25, 35, 45, 55, 65, 75, 85, 95], dtype=float)
    cases = np.array([0.01, 0.05, 0.2, 0.3, 0.5, 0.8, 1.0, 2.0, 3.0, 5.0])
    notes = percentile_class_notes(rank, cases)
    assert notes == ["<0.2", "0.2–0.5", "0.5–1.0", "1.0–3.0", "≥3.0"]


def test_the_map_classes_are_colored_by_the_middle_of_their_class_and_a_missing_value_stays_missing(
    figure,
):
    # 10 counties with a percentile and one without: two per class, lowest first
    percentiles = np.array(
        [5, 15, 25, 35, 45, 55, np.nan, 65, 75, 85, 95], dtype=float
    )
    values = figure.risk_class_values(percentiles)
    assert values[~np.isnan(values)].tolist() == [
        10,
        10,
        30,
        30,
        50,
        50,
        70,
        70,
        90,
        90,
    ]
    assert np.isnan(values[6])


def test_log_limits_are_the_ticks_just_outside_the_values(figure):
    # 1, 2, ... 9 times a power of ten, as low as possible and as high as needed
    assert figure.tight_log_limits(380, 10500) == (300, 20000)
    assert figure.tight_log_limits(520, 140000) == (500, 200000)
    # a value on a tick stays on it
    assert figure.tight_log_limits(100, 1000) == (100, 1000)


def test_cases_captured_toy_case(figure):
    # ten places at the percentiles 10, 20, ... 100; two have 10 cases each,
    # the one at the top of the ranking and the one at the middle
    percentiles = np.arange(10, 101, 10)
    cases = np.zeros(10)
    cases[[4, 9]] = 10
    # the top 20% of the places is the two above the 80th percentile (90, 100):
    # one of the two places with cases, so half of the cases
    assert figure.cases_captured(percentiles, cases, 20) == pytest.approx(50)
    assert figure.cases_captured(percentiles, cases, 100) == pytest.approx(100)
    # no case anywhere: there is no share of them (NaN, not 0 or 100)
    assert np.isnan(figure.cases_captured(percentiles, np.zeros(10), 20))


def test_cases_captured_leaves_out_tied_places_that_cross_the_cutoff(figure):
    # three places: the top one with 3 cases and two tied at the 50th percentile
    # with 6 and 0 cases. The top 34% is 2 places: the tie group does not fit in them,
    # so it is left out: 3 of the 9 cases (the top 67% fits it: 9 of 9)
    percentiles = np.array([50.0, 50.0, 100.0])
    cases = np.array([6.0, 0.0, 3.0])
    assert figure.cases_captured(percentiles, cases, 34) == pytest.approx(
        100 * 3 / 9
    )
    assert figure.cases_captured(percentiles, cases, 67) == pytest.approx(100)


def test_the_risk_panel_writes_the_captured_share_above_each_column(figure):
    cases, percentiles = risk_panel_inputs()
    captured = {name: 10.0 * k + 5 for k, name in enumerate(RANKINGS)}
    fig, ax = plt.subplots()
    figure.plot_2026_risk_percentiles(ax, cases, percentiles, captured)
    assert [t.get_text() for t in ax.texts] == ["5%", "15%", "25%", "35%"]
    # above the axes, one over each column
    assert all(t.get_position()[1] > 1 for t in ax.texts)
    assert [t.get_position()[0] for t in ax.texts] == list(figure.PANEL_C_X)
    # a dashed line where the top 20% starts: the 80th percentile
    dashed = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
    assert len(dashed) == 1
    assert list(dashed[0].get_ydata()) == [80, 80]
    plt.close(fig)
    # without `captured` there is neither
    fig, ax = plt.subplots()
    figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    assert not ax.texts and not ax.lines
    plt.close(fig)


def performance_all_cases(later_has_intervals=True):
    rows = []
    for metric in PERFORMANCE_METRICS:
        for k, model in enumerate(RANKINGS):
            for period in ("2022-2025", "2026"):
                has = period == "2022-2025" or later_has_intervals
                rows.append(
                    {
                        "metric": metric,
                        "model": model,
                        "condition": "All cases",
                        "period": period,
                        "value": 10.0 * (k + 1),
                        "lower": 5.0 if has else np.nan,
                        "upper": 95.0 if has else np.nan,
                    }
                )
    return pl.DataFrame(rows)


def test_each_metric_has_four_rankings_in_two_periods_with_a_gap(figure):
    fig, ax = plt.subplots(figsize=(20, 4))
    figure.plot_performance_bars_all_cases(
        ax, performance_all_cases(), "2022-2025", "2026"
    )
    bars = [p for p in ax.patches if p.get_width() > 0]
    assert len(bars) == 8 * len(PERFORMANCE_METRICS)
    assert count_error_bars(ax) == len(bars)
    # the y axis says which outcome the performance is of
    assert ax.get_ylabel() == (
        f"Performance,\n{figure.PERFORMANCE_LEVEL}+ cases (%)"
    )
    first = sorted(bars, key=lambda p: p.get_x())[:8]
    centres = np.array([p.get_x() + p.get_width() / 2 for p in first])
    # the rankings in the order of the panel, the earlier period first
    assert [p.get_height() for p in first] == [10, 20, 30, 40] * 2
    steps = np.diff(centres)
    assert steps[[0, 1, 2, 4, 5, 6]] == pytest.approx(figure.BARS_STEP)
    # a small gap between the two periods, and the metric centred on its tick
    assert steps[3] == pytest.approx(
        figure.BARS_STEP * (1 + figure.PERIOD_GAP)
    )
    assert centres.mean() == pytest.approx(0)
    # the later period is lighter; the bars have the colours of panel a
    colors = [c for _, c in figure.PANEL_C_RANKINGS.values()]
    for k, p in enumerate(first):
        assert mcolors.same_color(p.get_edgecolor(), colors[k % 4])
        assert p.get_facecolor()[3] == pytest.approx(
            figure.EARLIER_ALPHA if k < 4 else figure.LATER_ALPHA
        )
    # a legend for the colours and one for the shades, neither with a title
    legends = [c for c in ax.get_children() if type(c).__name__ == "Legend"]
    assert sorted(
        [t.get_text() for t in lg.get_texts()] for lg in legends
    ) == sorted([list(figure.PANEL_C_RANKINGS), ["2022\u20132025", "2026"]])
    assert all(lg.get_title().get_text() == "" for lg in legends)
    plt.close(fig)


def test_a_later_year_without_intervals_has_no_error_bars_in_panel_c(figure):
    fig, ax = plt.subplots(figsize=(20, 4))
    figure.plot_performance_bars_all_cases(
        ax, performance_all_cases(False), "2022-2025", "2026"
    )
    assert count_error_bars(ax) == 4 * len(PERFORMANCE_METRICS)
    plt.close(fig)


def test_rows_grid_makes_a_figure_as_tall_as_its_rows_add_up_to(figure):
    fig = plt.figure()
    inches = [3.0, 1.0, 2.0]
    grid = figure.rows_grid(fig, inches)
    assert fig.get_size_inches() == pytest.approx([20, sum(inches) / 0.95])
    ax = [fig.add_subplot(grid[k]) for k in (0, 2)]
    fig.canvas.draw()
    heights = [a.get_position().height * fig.get_size_inches()[1] for a in ax]
    # the rows are the heights asked for (the margins are outside the grid)
    assert heights == pytest.approx([3.0, 2.0])
    gap = (
        ax[0].get_position().y0 - ax[1].get_position().y1
    ) * fig.get_size_inches()[1]
    assert gap == pytest.approx(1.0)
    plt.close(fig)


def test_compress_swarms_pulls_in_only_the_columns_that_are_too_wide(figure):
    fig, ax = plt.subplots()
    wide = ax.scatter([0.0, 0.8, -0.8], [1, 2, 3])
    narrow = ax.scatter([1.0, 1.2, 0.8], [1, 2, 3])
    figure.compress_swarms(
        [(wide, 0.0, None, None), (narrow, 1.0, None, None)], 0.5
    )
    assert np.abs(wide.get_offsets()[:, 0]).max() == pytest.approx(0.5)
    assert wide.get_offsets()[1, 0] == pytest.approx(0.5)
    assert narrow.get_offsets()[:, 0].tolist() == [1.0, 1.2, 0.8]
    plt.close(fig)
