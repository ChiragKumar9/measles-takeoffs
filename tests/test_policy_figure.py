"""The violin panels of the nonmedical policy figure
(analysis/figure_nonmedical_exemption_policy_interventions.py: inside_95,
draw_violin, plot_violin_panel, strategy_base, on synthetic numbers)."""

import importlib.util
import os
import sys

import numpy as np
import pytest

for module in ("matplotlib", "geopandas", "jax"):
    pytest.importorskip(module)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from outbreak_size.interventions import (  # noqa: E402
    campaign_name,
    comparator_name,
)

ROOT = os.path.dirname(os.path.dirname(__file__))
SCRIPT = os.path.join(
    ROOT, "analysis", "figure_nonmedical_exemption_policy_interventions.py"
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
        spec = importlib.util.spec_from_file_location("policy_fig", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
        sys.argv = argv
        jax.config.update("jax_enable_x64", x64)
    return module


def test_a_violin_shows_the_draws_inside_their_95_interval(figure):
    draws = np.arange(1000.0)  # 0 ... 999
    inside = figure.inside_95(draws)
    low, high = np.percentile(draws, [2.5, 97.5])
    assert inside.min() >= low and inside.max() <= high
    # not clipped: nothing is piled on the edges, the tails are dropped
    assert len(inside) == int(((draws >= low) & (draws <= high)).sum())
    assert 940 <= len(inside) <= 960
    assert len(np.unique(inside)) == len(inside)


def test_the_dot_is_the_median_and_the_bar_the_middle_half(figure):
    draws = np.random.default_rng(0).normal(10, 2, 4000)
    fig, ax = plt.subplots()
    figure.draw_violin(ax, 0.0, draws, "#1D4ED8", 0.5)
    (line,) = ax.lines[:1]
    assert line.get_ydata()[0] == pytest.approx(np.median(draws))
    bar = ax.collections[-1].get_segments()[0]
    q25, q75 = np.percentile(draws, [25, 75])
    assert bar[:, 1].min() == pytest.approx(q25)
    assert bar[:, 1].max() == pytest.approx(q75)
    plt.close(fig)


def test_the_uniform_violin_is_hatched_and_the_others_are_not(figure):
    draws = np.random.default_rng(1).normal(5, 1, 500)
    fig, ax = plt.subplots()
    figure.draw_violin(
        ax, 0.0, draws, "0.6", 0.5, hatch=figure.HATCHES["uniform"]
    )
    figure.draw_violin(ax, 1.0, draws, "#10B981", 0.5)
    hatches = [
        c.get_hatch() for c in ax.collections if hasattr(c, "get_hatch")
    ]
    assert figure.HATCHES["uniform"] in hatches
    assert hatches.count(figure.HATCHES["uniform"]) == 1
    plt.close(fig)


def test_the_panel_has_one_group_per_label_and_the_first_strategy_leftmost(
    figure,
):
    rng = np.random.default_rng(2)
    order = ["uniform", "lowest_coverage", "highest_risk_counties"]
    groups = [
        (label, {s: rng.normal(m, 0.5, 300) for s, m in zip(order, (2, 6, 9))})
        for label in ("up to +3 pp", "up to +5 pp")
    ]
    fig, ax = plt.subplots()
    figure.plot_violin_panel(ax, groups, order)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "up to +3 pp",
        "up to +5 pp",
    ]
    dots = [
        line.get_xdata()[0] for line in ax.lines if line.get_marker() == "o"
    ]
    assert dots == sorted(dots[:3]) + sorted(
        dots[3:]
    )  # left to right in each group
    assert dots[0] < dots[1] < dots[2] < dots[3]
    assert ax.get_ylim()[0] == 0  # no negative draws: the axis starts at 0
    plt.close(fig)


def test_the_axis_goes_below_zero_only_for_differences(figure):
    rng = np.random.default_rng(3)
    groups = [("g", {"lowest_coverage": rng.normal(-1, 1, 300)})]
    fig, ax = plt.subplots()
    figure.plot_violin_panel(ax, groups, ["lowest_coverage"])
    assert ax.get_ylim()[0] < 0
    plt.close(fig)


def test_a_strategy_is_composed_from_the_campaign_or_the_uniform_comparator(
    figure,
):
    # the main design lowers the exemptions with the coverage (MAIN_EXEMPTIONS)
    assert figure.strategy_base(
        "highest_risk_counties", 5, "n8"
    ) == campaign_name(5, "link")
    assert figure.strategy_base("uniform", 3, "n8") == comparator_name(
        3, exemptions="link"
    )
    assert figure.strategy_base(
        "lowest_coverage", 5, "n8", "prop"
    ) == campaign_name(5, "prop")
    # the same number of counties: the comparator of the benchmark of 10% of the counties
    assert figure.strategy_base(
        "uniform", 5, "places_314_10"
    ) == comparator_name(5, exemptions="link", places=10)
    # the random counties are a share of the campaign that treats every county, like the targeted strategies
    assert figure.strategy_base("random_counties", 5, "n8") == campaign_name(
        5, "link"
    )
    # the comparator of a share of the residents has the share in its name
    assert figure.strategy_base("uniform", 5, "pop10") == comparator_name(
        5, exemptions="link", residents=10
    )
    assert (
        figure.strategy_base("uniform", 3, "pop20")
        == "link_uniform_pp_3pp_r20_resume"
    )


def test_the_same_number_of_counties_is_a_share_of_the_counties_of_the_country(
    figure,
):
    import polars as pl

    inputs = {"costs": pl.DataFrame({"fips": [str(i) for i in range(3137)]})}
    assert (
        figure.places_group(inputs) == "places_314_10"
    )  # 10% of 3,137 counties
    assert figure.places_group(inputs, 0.05) == "places_157_5"
    assert figure.places_group(inputs, 0.20) == "places_627_20"


def test_the_line_under_a_panel_names_the_strategies_that_miss_the_common_reach(
    figure,
):
    from types import SimpleNamespace

    import numpy as np

    pop = np.array([100.0, 300.0, 600.0, 1000.0])
    shares = {
        "counties_with_cases": np.array(
            [0.0, 0.0, 1.0, 0.0]
        ),  # 600 of 2000 = 30%
        "lowest_coverage": np.array([1.0, 1.0, 0.0, 0.0]),  # 20%
        "highest_risk_states_per_person": np.array(
            [0.0, 0.0, 1.0, 0.0]
        ),  # 30%
        "highest_nme_states": np.array([1.0, 1.0, 1.0, 0.0]),  # 50%
    }
    ctx = SimpleNamespace(
        inputs={"shares": {"pop10": shares}}, pop=pop, fips=list("abcd")
    )
    # the risk states of a panel of the same residents are ranked per resident: the violin keeps the name of the risk strategy
    order = [
        "uniform",
        "counties_with_cases",
        "lowest_coverage",
        "highest_risk_states",
        "highest_nme_states",
    ]
    text = figure.reach_text(ctx, "pop10", order)
    assert (
        "highest exemption states 50%" in text
        and "lowest-coverage counties 20%" in text
    )
    assert (
        "highest predicted risk states" not in text
    )  # it reaches the common 30%
    assert text.endswith("every other strategy 30%")
    # all the strategies reach the same: nothing to say
    same = {name: shares["counties_with_cases"] for name in shares}
    ctx = SimpleNamespace(
        inputs={"shares": {"n8": same}}, pop=pop, fips=list("abcd")
    )
    assert figure.reach_text(ctx, "n8", list(same)) is None
    # the same number of counties: counted, not weighed by residents
    counts = {
        "counties_with_cases": np.array([1.0, 1.0, 0.0, 0.0]),
        "highest_nme_states": np.array([1.0, 1.0, 1.0, 1.0]),
    }
    ctx = SimpleNamespace(
        inputs={"shares": {"places_2": counts}}, pop=pop, fips=list("abcd")
    )
    text = figure.reach_text(ctx, "places_2", list(counts))
    assert (
        text.startswith("Counties treated by")
        and "highest exemption states 4" in text
        and text.endswith("every other strategy 2")
    )


def test_all_counties_is_a_strategy_of_its_own_with_its_own_hatch(figure):
    import numpy as np

    inputs = {"open": np.array([True, False, True]), "shares": {"n8": {}}}
    assert figure.strategy_shares_of(
        inputs, "all_counties", "n8"
    ).tolist() == [1.0, 0.0, 1.0]
    # composed from the campaign that treats every county, not from a uniform comparator
    assert figure.strategy_base("all_counties", 5, "n8") == campaign_name(
        5, "link"
    )
    assert not figure.is_uniform("all_counties")
    assert figure.HATCHES["all_counties"] != figure.HATCHES["uniform"]
    assert (
        figure.MAIN_ORDER[0] == "uniform"
        and figure.MAIN_ORDER[-1] == "all_counties"
    )


def test_the_panel_has_no_zero_line_and_no_reference_line_unless_asked(figure):
    import numpy as np

    rng = np.random.default_rng(4)
    groups = [("g", {"lowest_coverage": rng.normal(-1, 1, 300)})]
    fig, ax = plt.subplots()
    figure.plot_violin_panel(ax, groups, ["lowest_coverage"])
    assert not [
        line
        for line in ax.lines
        if list(line.get_ydata()) == [0, 0] or line.get_linestyle() == "--"
    ]
    plt.close(fig)
    fig, ax = plt.subplots()
    figure.plot_violin_panel(ax, groups, ["lowest_coverage"], zero_line=True)
    assert [line for line in ax.lines if list(line.get_ydata()) == [0, 0]]
    plt.close(fig)


def test_the_axis_on_the_right_gives_the_cases_the_percent_is_of(figure):
    import numpy as np

    rng = np.random.default_rng(5)
    panel = dict(
        groups=[("g", {"lowest_coverage": rng.normal(20, 2, 300)})],
        order=["lowest_coverage"],
        title="t",
        reach=None,
        ylabel=None,
        baseline_cases=40000.0,
    )
    fig, ax = plt.subplots()
    figure.draw_panel(ax, panel)
    ax.set_ylim(0, 50)
    fig.canvas.draw()  # the axis on the right follows the left one when it is drawn
    right = ax.child_axes[0]
    assert right.get_ylabel() == "Median cases averted (N)"
    assert right.get_ylim() == pytest.approx(
        (0.0, 20000.0)
    )  # 50% of 40,000 cases
    assert ax.title.get_fontsize() >= 30  # the title is large
    plt.close(fig)


def test_the_legend_pairs_the_state_and_county_versions_in_columns(figure):
    import numpy as np

    fig = plt.figure()
    labels = figure.STRATEGY_LABELS
    # the main figure: columns of two: the random counties (alone: a blank under them), past cases and
    # coverage, exemptions (states, counties), predicted risk (states, counties); the legend fills the
    # columns first
    legend = figure.shared_legend(
        fig, [dict(order=list(figure.MAIN_FIGURE_ORDER))]
    )
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts == [
        labels["random_counties"],
        " ",
        labels["counties_with_cases"],
        labels["lowest_coverage"],
        labels["highest_nme_states"],
        labels["highest_nme_counties"],
        labels["highest_risk_states"],
        labels["highest_risk_counties"],
    ]
    assert legend._ncols == 4
    # the supplemental figures that also have the uniform comparator and the nationwide increase: the
    # references come first, the random counties with the uniform comparator
    legend = figure.shared_legend(fig, [dict(order=list(figure.MAIN_ORDER))])
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts[:4] == [
        labels["random_counties"],
        labels["uniform"],
        labels["all_counties"],
        " ",
    ]
    assert len(texts) == 10 and legend._ncols == 5
    # a strategy that is missing leaves a blank entry, so the rows stay aligned
    legend = figure.shared_legend(
        fig, [dict(order=["highest_importation_counties", "all_counties"])]
    )
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts == [
        labels["all_counties"],
        " ",
        labels["highest_importation_counties"],
        " ",
    ]
    plt.close(fig)


def test_each_criterion_has_one_hue_and_the_states_are_the_lighter_shade(
    figure,
):
    import matplotlib.colors as mcolors

    colors = figure.STRATEGY_COLORS
    for states, counties in (
        ("highest_nme_states", "highest_nme_counties"),
        ("highest_risk_states", "highest_risk_counties"),
    ):
        light, dark = (
            mcolors.rgb_to_hsv(mcolors.to_rgb(colors[states])),
            mcolors.rgb_to_hsv(mcolors.to_rgb(colors[counties])),
        )
        assert abs(light[0] - dark[0]) < 0.06  # the same hue
        assert light[2] > dark[2] and light[1] < dark[1]  # lighter and paler
    assert (
        colors["uniform"] == colors["all_counties"]
    )  # the two references differ only in their hatching
    assert set(figure.MAIN_ORDER) <= set(colors) and set(
        figure.MAIN_ORDER
    ) <= set(figure.STRATEGY_LABELS)


def test_the_main_figure_has_the_random_counties_and_the_targeted_strategies_only(
    figure,
):
    assert figure.MAIN_FIGURE_ORDER[0] == "random_counties"
    assert (
        "uniform" not in figure.MAIN_FIGURE_ORDER
        and "all_counties" not in figure.MAIN_FIGURE_ORDER
    )
    # the supplemental figures keep the uniform comparator
    assert (
        "uniform" in figure.MAIN_ORDER
        and "random_counties" in figure.MAIN_ORDER
    )
    # a grey violin without a hatch
    assert (
        figure.STRATEGY_COLORS["random_counties"] == "0.6"
        and "random_counties" not in figure.HATCHES
    )
    assert set(figure.MAIN_ORDER) <= set(figure.STRATEGY_COLORS) and set(
        figure.MAIN_ORDER
    ) <= set(figure.STRATEGY_LABELS)


def test_the_random_counties_are_whole_counties_taken_like_the_ranked_strategies(
    figure,
):
    from outbreak_size.interventions import walk_whole_units

    measure = np.array(
        [10.0, 20.0, 0.0, 30.0, 40.0, 5.0]
    )  # the third county cannot be treated
    n_draws = 50
    shares = figure.random_county_shares(
        measure, 45.0, n_draws, np.random.default_rng(0)
    )
    assert shares.shape == (n_draws, 6) and set(np.unique(shares)) <= {
        0.0,
        1.0,
    }
    assert (shares[:, 2] == 0).all()
    # each draw is the walk of its own random order (the same random numbers) to the target
    order = np.argsort(np.random.default_rng(0).random((n_draws, 5)), axis=1)
    open_counties = [0, 1, 3, 4, 5]
    by_county = dict(enumerate(measure))
    for draw in range(n_draws):
        units = [open_counties[i] for i in order[draw]]
        expected = set(walk_whole_units(units, by_county, 45.0))
        assert set(np.flatnonzero(shares[draw])) == expected
    # the residents treated are the closest the whole counties can come to the target
    reached = shares @ measure
    assert (
        np.abs(reached - 45.0).max() <= 25.0
        and len(np.unique(shares, axis=0)) > 5
    )
    # the same number of counties: exactly that many counties in every draw
    counted = figure.random_county_shares(
        (measure > 0).astype(float), 3.0, n_draws, np.random.default_rng(1)
    )
    assert (counted.sum(axis=1) == 3).all() and (counted[:, 2] == 0).all()
    # seeded: the same random numbers give the same counties
    again = figure.random_county_shares(
        measure, 45.0, n_draws, np.random.default_rng(0)
    )
    assert np.array_equal(shares, again)


def test_a_strategy_with_counties_of_its_own_in_each_draw_averts_the_cases_of_those_counties(
    figure,
):
    from types import SimpleNamespace

    # 2 draws, 3 counties: the cases that treating each county averts, summed over the years, and the
    # baseline's cases of each draw
    averted = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    total = np.array([10.0, 20.0])
    key = (campaign_name(5, "link"), "baseline", (2027,))
    per_draw = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    ctx = SimpleNamespace(
        cache={key: (averted, total)},
        inputs=None,
        loaders=None,
        importation=None,
        fips=None,
        random_shares=lambda group: per_draw,
    )
    # draw 0 treats counties 0 and 2: (1 + 3) / 10 = 40%; draw 1 treats county 1: 5 / 20 = 25%
    draws = figure.strategy_draws(
        ctx, "random_counties", 5, "n8", "baseline", [2027]
    )
    assert draws.tolist() == pytest.approx([40.0, 25.0])
    # the same counties in every draw: (1 + 3) / 10 = 40% and (4 + 6) / 20 = 50%
    same = figure.strategy_draws(
        ctx,
        "random_counties",
        5,
        "n8",
        "baseline",
        [2027],
        shares=np.array([1.0, 0.0, 1.0]),
    )
    assert same.tolist() == pytest.approx([40.0, 50.0])


def test_the_risk_strategies_are_ranked_per_resident_in_the_panels_of_the_same_residents_only(
    figure,
):
    # the panel of the same residents shows the per-resident ranking under the usual names
    assert (
        figure.ranked_as("highest_risk_counties", "pop10")
        == "highest_risk_counties_per_person"
    )
    assert (
        figure.ranked_as("highest_risk_states", "pop5")
        == "highest_risk_states_per_person"
    )
    # the panel of the same number of counties ranks by expected cases
    assert (
        figure.ranked_as("highest_risk_counties", "places_314_10")
        == "highest_risk_counties"
    )
    assert (
        figure.ranked_as("highest_risk_states", "places_314_10")
        == "highest_risk_states"
    )
    # the other strategies are not renamed
    assert (
        figure.ranked_as("highest_nme_states", "pop10") == "highest_nme_states"
    )
    assert (
        figure.ranked_as("lowest_coverage", "places_314_10")
        == "lowest_coverage"
    )
    # the main figure's panel of the same residents is the main share
    assert figure.MAIN_RESIDENTS_GROUP == "pop10"


def test_the_tables_list_the_random_counties_with_the_counties_of_each_draw(
    figure,
):
    from types import SimpleNamespace

    per_draw = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    inputs = {
        "shares": {
            "pop10": {"counties_with_cases": np.array([1.0, 0.0, 0.0])}
        },
        "open": np.array([True, True, True]),
    }
    listed = figure.strategy_list(
        inputs, ["pop10"], random_shares=lambda group: per_draw
    )
    random = [s for s in listed if s["strategy"] == "random_counties"]
    assert [s["points"] for s in random] == list(figure.CAMPAIGN_POINTS)
    assert all(
        s["shares"].shape == (2, 3)
        and s["base"] == campaign_name(s["points"], "link")
        for s in random
    )
    assert random[0]["label"] == figure.STRATEGY_LABELS["random_counties"]
    # without the random counties the list is the one of the other strategies
    assert "random_counties" not in [
        s["strategy"] for s in figure.strategy_list(inputs, ["pop10"])
    ]
    # the columns that follow from the counties: the means over the draws
    draws = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    ctx = SimpleNamespace(
        loaders=(lambda scenario, year: draws,),
        importation=lambda year: (np.ones((2, 3)), np.zeros((2, 3))),
        pop=np.array([10.0, 20.0, 30.0]),
    )
    strategy = dict(random[0], exemptions="link")
    extras = figure.strategy_extras(
        ctx,
        [strategy],
        "baseline",
        [2027],
        "Baseline",
        np.array([1.0, 0.0, 0.0]),
    ).row(0, named=True)
    assert extras["residents_treated"] == pytest.approx(15.0)  # (10 + 20) / 2
    assert extras["pct_of_us_residents"] == pytest.approx(25.0)  # 15 of 60
    assert extras["pct_residents_in_papers_top20"] == pytest.approx(
        50.0
    )  # all of draw 1's, none of draw 2's
    assert extras[
        "pct_of_baseline_cases_in_treated_counties"
    ] == pytest.approx(25.0)  # median of 1/6 and 5/15


def test_the_dose_check_leaves_out_the_random_counties_of_both_designs(figure):
    import polars as pl

    labels = {"baseline": "Baseline"}
    national = pl.DataFrame(
        {
            "vaccination_scenario": ["Baseline"] * 3,
            "group": ["pop10"] * 3,
            "strategy_key": [
                "lowest_coverage",
                "random_counties",
                "random_counties_proportional_nme",
            ],
            "intensity_pp": [5, 5, 5],
            "year": [2027] * 3,
            "doses": [10.0, 7.0, 7.0],
        }
    )
    doses = pl.DataFrame(
        {
            "vaccination_scenario": ["baseline"],
            "group": ["pop10"],
            "strategy": ["lowest_coverage"],
            "intensity_pp": [5],
            "year": [2027],
            "doses": [10.0],
        }
    )
    figure.check_doses_against_script_10(
        national, doses, labels
    )  # no row for the random counties is needed
    with pytest.raises(AssertionError, match="no doses"):
        figure.check_doses_against_script_10(
            national.with_columns(strategy_key=pl.lit("highest_nme_states")),
            doses,
            labels,
        )
