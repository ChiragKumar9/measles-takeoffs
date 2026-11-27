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
    """Two years with 10+ places: in 2022 the statistical model puts the
    place with all the cases first, the others rank it last; in 2024 the
    places are in a different order for each ranking."""
    rng = np.random.default_rng(0)
    rows = []
    for year, n in ((2022, 5), (2024, 8)):
        rows.append(
            pl.DataFrame(
                {
                    "year": [year] * n,
                    "cases_outbreak": rng.integers(10, 100, n),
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


def test_labels_are_spread_down_from_the_highest_and_never_closer_than_the_gap(
    figure,
):
    heights = figure.spread_labels([34.0, 33.0, 5.0])
    assert heights == pytest.approx([34.0, 34.0 - figure.LABEL_GAP, 5.0])
    # already apart: unchanged, whatever the order
    assert figure.spread_labels([5.0, 34.0, 20.0]) == pytest.approx(
        [5.0, 34.0, 20.0]
    )
    # three together: each a gap below the one above
    spread = figure.spread_labels([30.0, 30.0, 30.0])
    assert sorted(spread, reverse=True) == pytest.approx(
        [30.0, 30.0 - figure.LABEL_GAP, 30.0 - 2 * figure.LABEL_GAP]
    )


def test_panel_b_draws_the_two_models_and_the_two_baselines_with_their_values(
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
    assert ax.get_legend() is not None
    assert [t.get_text() for t in ax.get_legend().get_texts()] == names
    # every ranking has its value at the flag share written beside the line
    flag = int(np.argmin(np.abs(figure.SHARES - SHARE)))
    written = sorted(
        t.get_text() for t in ax.texts if t.get_text().endswith("%")
    )
    expected = sorted(f"{line.get_ydata()[flag]:.0f}%" for line in lines)
    assert written == expected
    # the curves are shares of the cases of the 10+ places: from 0 to 100
    for line in lines:
        y = np.asarray(line.get_ydata())
        assert y.min() >= 0 and y.max() <= 100 + 1e-9
    plt.close(fig)
