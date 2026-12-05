"""
Layout of the multi-panel figures, so that no space is left empty between the
panels: the rows have heights, and the gaps between them widths, in inches (no
guess of tight_layout), and the panel letters sit at the same height along a
row and at the same x down a column, from where the panels are drawn.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

# the part of the figure height that the rows and gaps fill (the rest is the
# margin that bbox_inches="tight" trims or extends)
USED = 0.95


def inch_grid(
    width, row_inches, gap_inches, ncols=1, wspace=0.0, left=0.08, right=0.98
):
    """A figure `width` inches wide with len(row_inches) rows of axes, row i
    row_inches[i] inches tall and gap_inches[i] inches above row i + 1.
    Returns the figure and the axes as an array of shape (rows, ncols)."""
    assert len(gap_inches) == len(row_inches) - 1
    heights = []
    for i, row in enumerate(row_inches):
        heights.append(row)
        if i < len(gap_inches):
            heights.append(gap_inches[i])
    fig = plt.figure(figsize=(width, sum(heights) / USED))
    grid = fig.add_gridspec(
        len(heights),
        ncols,
        height_ratios=heights,
        hspace=0,
        wspace=wspace,
        left=left,
        right=right,
        top=0.99,
        bottom=0.99 - USED,
    )
    axes = np.array(
        [
            [fig.add_subplot(grid[2 * row, col]) for col in range(ncols)]
            for row in range(len(row_inches))
        ]
    )
    return fig, axes


def align_panel_letters(fig, pad_inches=0.08):
    """Move the panel letters (the one-character bold texts of the axes) to
    the left of their column and above their row: all the letters of a column
    at the x of the leftmost drawn extent (y label included) of its panels,
    all the letters of a row at the height of the highest drawn extent (legend,
    title and y label included) of its panels. Call it after the panels are
    complete."""
    letters = [
        (ax, text)
        for ax in fig.axes
        for text in ax.texts
        if len(text.get_text()) == 1 and text.get_fontweight() in ("bold", 700)
    ]
    for _, text in letters:
        text.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    pad = pad_inches / fig.get_size_inches()[1]
    left, top = {}, {}
    for ax, _ in letters:
        spec = ax.get_subplotspec()
        # (get_tightbbox leaves out the part of a y label that is taller than
        # its axis, so the label is added)
        boxes = [ax.get_tightbbox(renderer)]
        if ax.yaxis.label.get_text():
            boxes.append(ax.yaxis.label.get_window_extent(renderer))
        box = inverse.transform_bbox(Bbox.union(boxes))
        column, row = spec.colspan.start, spec.rowspan.start
        left[column] = min(left.get(column, 1.0), box.x0)
        top[row] = max(top.get(row, 0.0), box.y1)
    for ax, text in letters:
        spec = ax.get_subplotspec()
        text.set_transform(fig.transFigure)
        x, y = left[spec.colspan.start], top[spec.rowspan.start] + pad
        text.set_position((x, y))
        text.set_ha("left")
        text.set_va("bottom")
        text.set_visible(True)
