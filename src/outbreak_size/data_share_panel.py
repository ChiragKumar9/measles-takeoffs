"""
The first panel of the supplemental figures of the imputed-data analysis and of
the sample subsets: how much of the data is of each kind (observed or imputed;
MMR coverage or all-vaccine coverage; known or unknown imports), in each period.
Each period has two bars of 100%, side by side: the county-years and the cases
(all the cases of the county-years), each split into the kinds. The first kind
is solid and the others are hatched. A legend in a box above the axes at the
left names the kinds.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import Patch

from outbreak_size.model_colors import EARLIER_PERIOD_COLOR, LATER_PERIOD_COLOR

PERIODS = ("2011-2020", "2021-2025")
PERIOD_COLOR = {
    PERIODS[0]: EARLIER_PERIOD_COLOR,
    PERIODS[1]: LATER_PERIOD_COLOR,
}
# the two bars of a period: the label of its tick and the column that is summed
# (None counts the rows, the county-years)
BARS = (("County-\nyears", None), ("Cases", "cases"))
BAR_WIDTH = 0.9
# the x position of the two bars of each period: the bars of a period nearly
# touch, the periods are apart
CENTERS = {PERIODS[0]: (0.0, 1.0), PERIODS[1]: (2.6, 3.6)}
# a share below this (%) is written beside its bar, not inside it
INSIDE_LABEL_MIN = 7
# the least distance (%) between the labels beside one bar
LABEL_GAP = 4.5
HATCH_LINEWIDTH = 1.6


def amount(rows, column):
    """The county-years (the rows) or the cases (the sum of `column`) of
    `rows`."""
    if column is None:
        return rows.height
    return int(rows[column].fill_null(0).sum())


def shares(rows, kinds, column):
    """{kind: its share (%) of the county-years or of the cases of `rows`}."""
    total = amount(rows, column)
    assert total > 0, "no county-years or no cases in a period"
    return {
        kind: 100 * amount(rows.filter(pl.col("kind") == kind), column) / total
        for kind in kinds
    }


def plot_data_share(ax, rows, kinds, hatch, ncol=None):
    """
    The share of each kind among the county-years and among the cases of each
    period.

    rows: one row per county-year, with `period` (one of PERIODS), `kind` (one
    of `kinds`) and `cases`; kinds: the kinds in the order of the stack, the
    first solid; hatch: {kind: the hatch of the kind, or None}; ncol: the
    columns of the legend (default: one row of all the kinds).
    """
    with plt.rc_context({"hatch.linewidth": HATCH_LINEWIDTH}):
        for period in PERIODS:
            period_rows = rows.filter(pl.col("period") == period)
            color = PERIOD_COLOR[period]
            for (_, column), x in zip(BARS, CENTERS[period]):
                share = shares(period_rows, kinds, column)
                assert abs(sum(share.values()) - 100) < 1e-6, (
                    "a county-year of the period has no kind"
                )
                bottom, beside = 0.0, []
                for kind in kinds:
                    ax.bar(
                        x,
                        share[kind],
                        bottom=bottom,
                        width=BAR_WIDTH,
                        facecolor=mcolors.to_rgba(
                            color, 0.9 if kind == kinds[0] else 0.35
                        ),
                        edgecolor=color,
                        linewidth=1.2,
                        hatch=hatch[kind],
                        zorder=2,
                    )
                    middle = bottom + share[kind] / 2
                    if share[kind] >= INSIDE_LABEL_MIN:
                        ax.text(
                            x,
                            middle,
                            f"{share[kind]:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=22,
                            color="white" if kind == kinds[0] else "black",
                            fontweight="bold",
                        )
                    elif share[kind] > 0.05:
                        beside.append((middle, share[kind]))
                    bottom += share[kind]
                label_beside(ax, x, x == CENTERS[period][0], beside)
    ax.set_xticks([x for period in PERIODS for x in CENTERS[period]])
    ax.set_xticklabels(
        [
            f"{label}\nn = {amount(rows.filter(pl.col('period') == p), c):,}"
            for p in PERIODS
            for label, c in BARS
        ],
        fontsize=15,
    )
    for period in PERIODS:
        ax.text(
            sum(CENTERS[period]) / 2,
            -0.24,
            period,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=26,
        )
    ax.set_xlim(-1.15, 4.7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of total (%)")
    # the legend in a box above the axes at the left
    ax.legend(
        handles=[
            Patch(
                facecolor=mcolors.to_rgba(
                    "gray", 0.9 if kind == kinds[0] else 0.35
                ),
                edgecolor="gray",
                hatch=hatch[kind],
                label=kind,
            )
            for kind in kinds
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=len(kinds) if ncol is None else ncol,
        frameon=True,
        edgecolor="black",
        fontsize=16,
        handlelength=1.5,
        columnspacing=1.0,
    )


def label_beside(ax, x, left, labels):
    """Writes the shares (%) that do not fit inside a bar beside it, at its left
    or right, from the top down and at least LABEL_GAP apart. labels: [(height
    of the segment, share)] from the bottom up."""
    previous = None
    for height, share in reversed(labels):
        height = (
            height if previous is None else min(height, previous - LABEL_GAP)
        )
        previous = height
        ax.text(
            x - BAR_WIDTH / 2 - 0.04 if left else x + BAR_WIDTH / 2 + 0.04,
            height,
            f"{share:.1f}%",
            ha="right" if left else "left",
            va="center",
            fontsize=20,
        )
