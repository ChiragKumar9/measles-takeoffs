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
        "Model",
        "Period",
        "Cases",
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


def test_the_totals_panel_has_a_tick_at_each_power_of_ten_it_reaches(figure):
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)
    figure.plot_2026_totals(
        ax,
        2664,
        rng.lognormal(7, 0.5, 500),  # about 1,100 (95% from ~400 to ~3,000)
        rng.lognormal(6.3, 0.1, 500),
    )
    ticks = [t.get_text() for t in ax.get_yticklabels()]
    assert ticks[:1] == ["100"] and ticks[-1] == "10,000"
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Observed\n(December)",
        "Statistical",
        "Mechanistic",
    ]
    assert ax.get_yscale() == "log"
    plt.close(fig)


def risk_panel_inputs(places_without_cases=300):
    rng = np.random.default_rng(1)
    cases = np.array([0] * places_without_cases + [3] * 40 + [12] * 8 + [700])
    percentiles = {
        name: rng.uniform(0, 100, len(cases))
        for name in ("Statistical", "Mechanistic", "Vaccine coverage only")
    }
    return cases, percentiles


def test_the_risk_panel_has_a_column_of_dots_for_each_ranking(figure):
    cases, percentiles = risk_panel_inputs()
    fig, ax = plt.subplots()
    swarms = figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Statistical",
        "Mechanistic",
        "Vaccine\ncoverage only",
    ]
    assert tuple(ax.get_ylim()) == (0, 100)
    assert len(ax.collections) == 3 == len(swarms)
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
    assert len(set(colors)) == 3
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
    percentiles = {
        name: rng.uniform(97, 100, len(cases))
        for name in ("Statistical", "Mechanistic", "Vaccine coverage only")
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    figure.plot_2026_risk_percentiles(ax, cases, percentiles)
    box = ax.get_window_extent()
    points_per_x = box.width * 72 / fig.dpi / np.diff(ax.get_xlim())[0]
    edges = []
    for collection in ax.collections:
        x = (collection.get_offsets()[:, 0] - ax.get_xlim()[0]) * points_per_x
        radius = np.sqrt(collection.get_sizes() / np.pi)
        edges.append(((x - radius).min(), (x + radius).max()))
    for (_, right), (left, _) in zip(edges, edges[1:]):
        assert right < left
    plt.close(fig)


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
