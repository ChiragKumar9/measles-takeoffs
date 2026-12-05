"""Panel b of analysis/figure_supplemental_flag_discordance.py (the cases
found by the two models and the two baselines, on synthetic numbers)."""

import importlib.util
import os

import numpy as np
import polars as pl
import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from outbreak_size.flag_discordance import (  # noqa: E402
    BASELINE_SCORES,
    MECHANISTIC_SCORE,
    SHARE,
    STATISTICAL_SCORE,
)

ROOT = os.path.dirname(os.path.dirname(__file__))
SCRIPT = os.path.join(
    ROOT, "analysis", "figure_supplemental_flag_discordance.py"
)


@pytest.fixture(scope="module")
def figure():
    """The script as a module (its main program does not run)."""
    spec = importlib.util.spec_from_file_location("discordance_fig", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grouped_places():
    """Three years of places with a case: the places are in a different order
    for each ranking and year (the last year is 2026, the solid curves)."""
    rng = np.random.default_rng(0)
    rows = []
    for year, n in ((2022, 5), (2024, 8), (2026, 12)):
        cases = rng.integers(10, 100, n)
        rows.append(
            pl.DataFrame(
                {
                    "year": [year] * n,
                    "cases_outbreak": cases,
                    **{
                        f"{score} percentile": 100 * rng.permutation(n) / n
                        + 100 / n
                        for score in (
                            STATISTICAL_SCORE,
                            MECHANISTIC_SCORE,
                            *BASELINE_SCORES,
                        )
                    },
                }
            )
        )
    return pl.concat(rows)


def test_the_concentration_panel_draws_the_two_models_and_the_two_baselines(
    figure,
):
    fig, ax = plt.subplots()
    figure.plot_cases_found(ax, grouped_places())
    names = [name for name, *_ in figure.CURVES]
    assert names[0] == "Statistical" and names[1].startswith("Mechanistic")
    assert names[2:] == ["Population size", "Prior cases"]
    lines = [line for line in ax.get_lines() if line.get_label() in names]
    assert [line.get_label() for line in lines] == names
    # the models' lines are thicker than the baselines'
    assert lines[0].get_linewidth() > lines[2].get_linewidth()
    # the solid lines are the last year, the dashed ones the mean of the years
    assert all(line.get_linestyle() == "-" for line in lines)
    dashed = [line for line in ax.get_lines() if line.get_linestyle() == "--"]
    assert len(dashed) == len(names)
    # the legend of panel b says what the colours and the line styles are
    assert ax.get_legend() is None
    # the solid lines are drawn over the dashed ones
    assert min(line.get_zorder() for line in lines) > max(
        line.get_zorder() for line in dashed
    )
    # no points and no values written on the curves
    assert not ax.texts and not ax.collections
    # the curves are shares of the outbreak cases of the places with a case
    for line in lines:
        y = np.asarray(line.get_ydata())
        assert y.min() >= 0 and y.max() <= 100 + 1e-9
    plt.close(fig)
