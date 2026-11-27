"""The data-share panel of the supplemental figures
(outbreak_size.data_share_panel)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402

from outbreak_size.data_share_panel import (  # noqa: E402
    BAR_WIDTH,
    CENTERS,
    LABEL_GAP,
    PERIODS,
    amount,
    plot_data_share,
    shares,
)

KINDS = ["Observed", "Exemptions imputed", "MMR coverage imputed"]
HATCH = {KINDS[0]: None, KINDS[1]: "..", KINDS[2]: "///"}


def county_years():
    """2011-2020: 10 county-years (6 observed with 10 cases each, 3 with the
    exemptions imputed with 5 each, 1 with the MMR coverage imputed with 20);
    2021-2025: 5 county-years (4 observed with 100 cases each, 1 imputed with
    1 case)."""
    rows = (
        [(PERIODS[0], KINDS[0], 10)] * 6
        + [(PERIODS[0], KINDS[1], 5)] * 3
        + [(PERIODS[0], KINDS[2], 20)]
        + [(PERIODS[1], KINDS[0], 100)] * 4
        + [(PERIODS[1], KINDS[1], 1)]
    )
    return pl.DataFrame(rows, schema=["period", "kind", "cases"], orient="row")


def test_the_shares_are_of_the_county_years_and_of_the_cases():
    first = county_years().filter(pl.col("period") == PERIODS[0])
    assert amount(first, None) == 10 and amount(first, "cases") == 95
    by_rows = shares(first, KINDS, None)
    assert by_rows == pytest.approx(
        {KINDS[0]: 60.0, KINDS[1]: 30.0, KINDS[2]: 10.0}
    )
    by_cases = shares(first, KINDS, "cases")
    assert by_cases == pytest.approx(
        {
            KINDS[0]: 100 * 60 / 95,
            KINDS[1]: 100 * 15 / 95,
            KINDS[2]: 100 * 20 / 95,
        }
    )
    assert sum(by_cases.values()) == pytest.approx(100)


def test_a_period_without_cases_has_no_share_of_cases():
    rows = county_years().with_columns(pl.lit(0).alias("cases"))
    with pytest.raises(AssertionError):
        shares(rows.filter(pl.col("period") == PERIODS[0]), KINDS, "cases")


def test_each_period_has_a_bar_of_the_county_years_and_one_of_the_cases():
    fig, ax = plt.subplots()
    plot_data_share(ax, county_years(), KINDS, HATCH)
    # two periods, two bars each, three kinds in each
    assert len(ax.patches) == 2 * 2 * 3
    centers = sorted(
        {round(p.get_x() + p.get_width() / 2, 6) for p in ax.patches}
    )
    assert centers == sorted(x for c in CENTERS.values() for x in c)
    # the tick of each bar says what it counts
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "County-\nyears\nn = 10",
        "Cases\nn = 95",
        "County-\nyears\nn = 5",
        "Cases\nn = 401",
    ]
    assert ax.get_ylim() == (0, 100)
    assert ax.get_ylabel() == "Share of total (%)"
    # the first kind is solid, the others hatched, in every bar
    hatches = [p.get_hatch() for p in ax.patches[:3]]
    assert hatches == [None, "..", "///"]
    # a bar is 100% in all
    for x in centers:
        height = sum(
            p.get_height()
            for p in ax.patches
            if round(p.get_x() + p.get_width() / 2, 6) == x
        )
        assert height == pytest.approx(100)
    plt.close(fig)


def test_the_legend_is_a_box_above_the_axes_at_the_left_with_the_kinds():
    fig, ax = plt.subplots()
    plot_data_share(ax, county_years(), KINDS, HATCH)
    legend = ax.get_legend()
    assert legend.get_frame_on()
    assert [t.get_text() for t in legend.get_texts()] == KINDS
    assert legend._ncols == len(KINDS)  # in a row
    fig.canvas.draw()
    box = legend.get_window_extent().transformed(ax.transAxes.inverted())
    assert box.y0 >= 1.0 and box.x0 >= -0.05  # above the axes, at the left
    plt.close(fig)


def test_a_small_share_is_written_beside_its_bar_and_the_labels_are_apart():
    fig, ax = plt.subplots()
    plot_data_share(ax, county_years(), KINDS, HATCH)
    inside = [
        t for t in ax.texts if t.get_ha() == "center" and "%" in t.get_text()
    ]
    beside = [t for t in ax.texts if t.get_ha() in ("left", "right")]
    # the bars of the first period: the cases of 5/95 and 20/95 and the
    # county-years of 30% and 10% are inside; none is below 7%
    assert {t.get_text() for t in inside} >= {
        "60%",
        "30%",
        "10%",
        "63%",
        "16%",
        "21%",
    }
    # the second period has 20% imputed of its county-years (inside), and in
    # its cases 0.2% beside: a label to the right of the bar, since it is the
    # second bar of the period
    texts = {t.get_text(): t for t in beside}
    assert "0.2%" in texts
    right_edge = CENTERS[PERIODS[1]][1] + BAR_WIDTH / 2
    assert texts["0.2%"].get_position()[0] > right_edge
    plt.close(fig)


def test_labels_beside_a_bar_are_at_least_a_gap_apart():
    # two thin segments at the top of the bar of the county-years of the later
    # period would write their labels on top of each other
    from outbreak_size.data_share_panel import label_beside

    fig, ax = plt.subplots()
    label_beside(ax, 2.6, True, [(97.3, 4.9), (99.3, 1.3)])
    heights = sorted(t.get_position()[1] for t in ax.texts)
    assert heights[1] - heights[0] >= LABEL_GAP - 1e-9
    assert max(heights) == pytest.approx(99.3)  # the top one stays in place
    plt.close(fig)
