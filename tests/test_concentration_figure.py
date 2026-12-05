"""The case-concentration figure of simulated worlds
(analysis/figure_validation_and_risk_projections.py: world_panel,
plot_world_panel, plot_case_concentration_worlds, on synthetic numbers)."""

import importlib.util
import os
import sys

import numpy as np
import pytest

for module in ("matplotlib", "geopandas", "jax"):
    pytest.importorskip(module)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from outbreak_size.concentration import (  # noqa: E402
    GRID,
    MECHANISTIC,
    STATISTICAL,
    top_share,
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


def world_curves(n_worlds, seed):
    """n_worlds curves of the cumulative share, increasing from 0 to 100."""
    rng = np.random.default_rng(seed)
    steps = rng.random((n_worlds, len(GRID))) ** 8
    curves = np.cumsum(steps, axis=1)
    curves = 100 * (curves - curves[:, :1]) / (curves[:, -1:] - curves[:, :1])
    return curves


def one_year(seed):
    return {
        "worlds": {
            STATISTICAL: {
                "all": world_curves(30, seed),
                "outbreak": world_curves(30, seed + 1),
            },
            MECHANISTIC: {
                "all": world_curves(30, seed + 2),
                "outbreak": world_curves(30, seed + 3),
            },
        },
        "imports": world_curves(30, seed + 4),
        "observed": {
            "all": world_curves(1, seed + 5)[0],
            "outbreak": world_curves(1, seed + 6)[0],
        },
    }


def test_a_panel_averages_the_years_before_the_band_and_averages_the_observed_curves(
    figure,
):
    years = [one_year(0), one_year(10)]
    panel = figure.world_panel("t", years, "all")
    expected = np.mean(
        [y["worlds"][STATISTICAL]["all"] for y in years], axis=0
    )
    median, lower, upper = panel["models"][STATISTICAL]
    assert median == pytest.approx(np.median(expected, axis=0))
    assert lower == pytest.approx(np.percentile(expected, 2.5, axis=0))
    assert panel["observed"] == pytest.approx(
        np.mean([y["observed"]["all"] for y in years], axis=0)
    )
    assert (
        len(panel["observed_years"]) == 2
    )  # the thin lines: the single years
    assert panel["worlds"] is None and panel["imports"] is not None
    # outbreak cases: no imports world; a single year has no thin lines; the
    # single worlds are kept only when asked for
    single = figure.world_panel(
        "t", [one_year(0)], "outbreak", show_worlds=True
    )
    assert single["imports"] is None and single["observed_years"] is None
    assert len(single["worlds"][MECHANISTIC]) == figure.SINGLE_WORLDS


def test_a_panel_draws_the_share_of_the_cases_in_the_top_x_percent(figure):
    panel = figure.world_panel("Title", [one_year(0)], "all", show_worlds=True)
    fig, ax = plt.subplots()
    figure.plot_world_panel(ax, panel, log_x=False)
    assert ax.get_title() == "Title" and ax.get_ylim() == (0, 100)
    observed = ax.get_lines()[-1]  # the observed line is drawn last, dashed
    assert observed.get_color() == "black" and observed.get_linestyle() == "--"
    assert np.asarray(observed.get_ydata()) == pytest.approx(
        top_share(panel["observed"])
    )
    # 20 single worlds for each model, a band and a median for each model and
    # for the imports alone
    assert len(ax.get_lines()) == 2 * figure.SINGLE_WORLDS + 3 + 1
    assert len(ax.collections) == 3
    plt.close(fig)


def test_the_log_axis_starts_at_a_tenth_of_a_percent_and_keeps_the_curves(
    figure,
):
    panel = figure.world_panel("t", [one_year(0)], "all")
    fig, ax = plt.subplots()
    figure.plot_world_panel(ax, panel, log_x=True)
    assert ax.get_xscale() == "log" and ax.get_xlim() == (0.1, 100)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "0.1",
        "1",
        "10",
        "100",
    ]
    line = ax.get_lines()[-1]
    assert min(line.get_xdata()) == pytest.approx(0.1)
    assert len(line.get_xdata()) == len(line.get_ydata()) < len(GRID)
    assert line.get_ydata()[-1] == pytest.approx(100)
    plt.close(fig)


def test_the_figure_has_seven_panels_logarithmic_in_rows_one_and_three(
    figure, monkeypatch
):
    seen = {}
    monkeypatch.setattr(
        matplotlib.figure.Figure, "savefig", lambda self, *a, **k: None
    )
    monkeypatch.setattr(plt, "close", lambda fig: seen.update(fig=fig))
    years = [one_year(0), one_year(10)]
    later = one_year(20)
    scenarios = ["no_change", "baseline"]
    bands = {
        s: {
            key: tuple(world_curves(1, i)[0] for _ in range(3))
            for i, key in enumerate(("2027", "2030", "cumulative"))
        }
        for s in scenarios
    }
    colors = {"no_change": "#525252", "baseline": "#8B4513"}
    figure.plot_case_concentration_worlds(
        validation_panels=[
            figure.world_panel("a", years, "all"),
            figure.world_panel("b", [later], "all", show_worlds=True),
        ],
        outbreak_panels=[
            figure.world_panel("c", years, "outbreak"),
            figure.world_panel("d", [later], "outbreak", show_worlds=True),
        ],
        scenario_curves=bands,
        scenario_colors=colors,
        output_path="unused",
    )
    axes = seen["fig"].axes
    assert len(axes) == 7
    assert [ax.get_xscale() for ax in axes] == [
        "log", "log", "linear", "linear", "log", "log", "log",
    ]  # fmt: skip
    legends = [
        [t.get_text() for t in ax.get_legend().get_texts()]
        for ax in (axes[0], axes[2], axes[4])
    ]
    assert legends[0][0] == "Observed cases"
    assert any(text.startswith("Imports alone") for text in legends[0])
    assert not any(text.startswith("Imports alone") for text in legends[1])
    assert legends[2][:2] == [
        "No changes in vaccination",
        "Vaccination trends continue",
    ]
    # plain legends: the bands have no legend entry of their own
    assert len(legends[2]) == 2
    for ax in axes:
        assert ax.get_xlabel() == "Top % of counties"
    assert axes[0].get_ylabel() == "% of cases"
    assert axes[2].get_ylabel() == "% of outbreak cases"
    assert not any("benchmark" in t.lower() for text in legends for t in text)
