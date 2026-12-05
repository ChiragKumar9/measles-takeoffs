"""
The vaccination rows of a policy scenario once an intervention is applied
(see analysis/10_nme_policy_scenarios.py for the interventions and
analysis/11_run_nme_policy_analyses.py for the projections that use them),
and the coverage change after a state bans nonmedical exemptions that the
ban interventions are based on.
"""

import numpy as np
import polars as pl
from addfips import AddFIPS
from scipy import stats
from scipy.optimize import brentq

from outbreak_size.doses import additional_doses

# the model's covariates: the vaccination variables an intervention changes,
# then the demographic ones it does not
FEATURE_COLS = [
    "estimated_mmr_cov",
    "nonmed_exempt_pct",
    "med_exempt_pct",
    "fraction_under_5",
    "fraction_school_aged",
    "avg_house_size",
    "std_house_size",
    "fraction_public",
    "fraction_white",
    "fraction_graduate_degree",
    "log_population_density",
    "log_income",
]

# the vaccination variables of FEATURE_COLS: the ones an intervention changes
VACCINATION_COLS = FEATURE_COLS[:3]

# the states with a ban on nonmedical exemptions, and the year of the ban: the
# interventions remove these bans (or extend them to more states), and the
# vaccination scenarios never bring exemptions back in these states
STATES_WITH_BANS = {
    "California": 2016,
    "Maine": 2021,
    "New York": 2019,
    "Connecticut": 2022,
}


def build_projection_rows(
    vax_df: pl.DataFrame, intervention_base: pl.DataFrame, intervention: str
) -> pl.DataFrame:
    """
    The projection rows of a vaccination scenario with an intervention
    applied.

    The rows stay in the order of vax_df: the county spatial effects of the
    baseline projection are reused by position, so reordering the rows (moving
    the intervened counties to the top, say) would give every county the
    spatial effect of another one. Only the intervened counties' values
    change:
      - the placebo (a change of 0), and every intervention named by
        resume_name (the "boost, then resume declining" variants, which are all
        the interventions of the policy figure): the scenario's projected values
        plus the delta of the intervention base, so the county evolves forward
        from there and the scenario's trend goes on after the one-time change
      - all other interventions: the vaccination variables of the
        intervention base (the rows of 2027 of the scenario (of the baseline
        for the baseline-only interventions) with the intervention applied,
        see analysis/10_nme_policy_scenarios.py and base_file_name) are
        kept in every projection year unless the scenario is more protective
        that year: the county has the higher of the two coverages and the
        lower of the two nonmedical and of the two medical exemption rates.
        The demographic columns are the scenario's
    """
    applied = intervention_base.filter(pl.col("intervention_applied"))
    is_intervened = pl.col("fips").is_in(applied["fips"].to_list())

    if intervention == PLACEBO or intervention.endswith(RESUME_SUFFIX):
        deltas = applied.select("fips", "mmr_cov_delta", "nme_delta")
        rows = (
            vax_df.join(deltas, on="fips", how="left", maintain_order="left")
            .with_columns(
                estimated_mmr_cov=pl.when(is_intervened)
                .then(
                    (
                        pl.col("estimated_mmr_cov") + pl.col("mmr_cov_delta")
                    ).clip(0.0, 100.0)
                )
                .otherwise(pl.col("estimated_mmr_cov")),
                nonmed_exempt_pct=pl.when(is_intervened)
                .then(
                    (pl.col("nonmed_exempt_pct") + pl.col("nme_delta")).clip(
                        0.0, 100.0
                    )
                )
                .otherwise(pl.col("nonmed_exempt_pct")),
            )
            .drop("mmr_cov_delta", "nme_delta")
        )
    else:
        frozen = applied.select("fips", *VACCINATION_COLS).rename(
            {col: f"{col}_frozen" for col in VACCINATION_COLS}
        )
        # in an intervened county each vaccination variable takes the more
        # protective of its frozen value and the scenario's value of the year:
        # the higher coverage, the lower exemption rates (the demographic
        # columns are the scenario's)
        better = {
            "estimated_mmr_cov": pl.max_horizontal,
            "nonmed_exempt_pct": pl.min_horizontal,
            "med_exempt_pct": pl.min_horizontal,
        }
        rows = (
            vax_df.join(frozen, on="fips", how="left", maintain_order="left")
            .with_columns(
                [
                    pl.when(is_intervened)
                    .then(better[col](pl.col(f"{col}_frozen"), pl.col(col)))
                    .otherwise(pl.col(col))
                    .alias(col)
                    for col in VACCINATION_COLS
                ]
            )
            .drop([f"{col}_frozen" for col in VACCINATION_COLS])
        )
    return rows.with_columns(intervention_applied=is_intervened)


def state_coverage_changes(
    df: pl.DataFrame, state: str, ban_year: int
) -> pl.DataFrame:
    """
    How the MMR coverage of each county of a state changed after the state
    banned nonmedical exemptions (NMEs).

    df has one row per county-year, with the columns state, year, county, fips,
    nonmed_exempt_pct and estimated_mmr_cov (both percentages). The result has
    one row per county of the year before the ban (in that year's order), with
    its NME rate then (nonmed_exempt_pct, the rate a ban removes) and the
    coverage change, in percentage points, from that year to:
      - the ban year (estimated_mmr_cov_change_policy_year),
      - the year after (estimated_mmr_cov_change_1yr),
      - two years after (estimated_mmr_cov_change_2yr).
    A change is null for a county with no row in the later year.
    """
    for col, dtype in (
        ("fips", pl.String),
        ("nonmed_exempt_pct", pl.Float64),
        ("estimated_mmr_cov", pl.Float64),
    ):
        # fips must stay a string (an integer drops the leading zero), and
        # both percentages must be floats
        if df.schema[col] != dtype:
            raise ValueError(f"{col} must be {dtype}, not {df.schema[col]}")

    def one_year(year: int, columns: list[str]) -> pl.DataFrame:
        return df.filter(
            (pl.col("state") == state) & (pl.col("year") == year)
        ).select(columns)

    changes = one_year(
        ban_year - 1,
        ["state", "year", "county", "fips", "nonmed_exempt_pct"]
        + ["estimated_mmr_cov"],
    )
    for label, year, suffix in (
        ("year-1", ban_year - 1, None),
        ("policy year", ban_year, "_policy_year"),
        ("+1", ban_year + 1, "_1yr"),
        ("+2", ban_year + 2, "_2yr"),
    ):
        table = (
            changes
            if suffix is None
            else one_year(
                year,
                ["fips", "year", "nonmed_exempt_pct", "estimated_mmr_cov"],
            )
        )
        # a county is matched across years by its fips, so a missing or
        # repeated fips would match it to the wrong county (or to two rows)
        if (
            table["fips"].null_count() > 0
            or table["fips"].n_unique() != table.height
        ):
            raise ValueError(
                f"{state}: the {label} rows must have one non-null fips per county"
            )
        if suffix is not None:
            changes = changes.join(
                table,
                on="fips",
                how="left",
                suffix=suffix,
                maintain_order="left",
            ).with_columns(
                (
                    pl.col(f"estimated_mmr_cov{suffix}")
                    - pl.col("estimated_mmr_cov")
                ).alias(f"estimated_mmr_cov_change{suffix}")
            )
    return changes


def coverage_change_fit(
    changes: pl.DataFrame, change_col: str
) -> tuple[float, float, float, float]:
    """
    The Theil-Sen line of the coverage change on the county's NME rate before
    the ban: (slope, intercept, slope lower bound, slope upper bound), with
    the slope's 95% confidence interval. A ban is assumed to raise the
    coverage of a county by slope * (its NME rate) + intercept percentage
    points (the regression of panel b of the policy figure). changes stacks state_coverage_changes of
    several states, and change_col is one of its change columns; counties
    with a null change are left out of the fit.
    """
    fit_rows = changes.select("nonmed_exempt_pct", change_col).drop_nulls()
    return stats.theilslopes(
        fit_rows[change_col].to_numpy(),
        fit_rows["nonmed_exempt_pct"].to_numpy(),
    )


def states_with_exemptions(
    base_df: pl.DataFrame, banned_states: list[str]
) -> list[str]:
    """The states without a ban that have a county with a nonmedical
    exemption rate above 0 (the states where a ban would change something)."""
    return (
        base_df.filter(~pl.col("state").is_in(banned_states))
        .group_by("state")
        .agg(pl.col("nonmed_exempt_pct").max().alias("max_nme"))
        .filter(pl.col("max_nme") > 0)["state"]
        .to_list()
    )


def top_exemption_states(base_df: pl.DataFrame, n: int = 5) -> list[str]:
    """The n states with the highest nonmedical exemption rate, where a
    state's rate is the average over its counties weighted by their number of
    children under 5 (the population times the fraction under 5): the rate
    among the state's young children."""
    children = pl.col("pop") * pl.col("fraction_under_5")
    return (
        base_df.group_by("state")
        .agg(
            weighted_nme=(
                pl.col("nonmed_exempt_pct") * children / children.sum()
            ).sum()
        )
        .sort(["weighted_nme", "state"], descending=[True, False])
        .head(n)["state"]
        .to_list()
    )


# --- the budgets and the ranked lists of the strategies -----------------------
# A strategy treats the places of a ranked list one after the other until the
# doses of a budget are spent (see analysis/10_nme_policy_scenarios.py); the
# budgets are the doses of a coverage increase of BUDGET_POINTS percentage
# points in the counties that hold BUDGET_SHARE of the kindergarten cohort.
BUDGET_POINTS = (1, 3, 5, 10)
BUDGET_SHARE = 0.1

# the uniform comparator raises every county by the same number of percentage
# points: 0.1, 0.3, 0.5 and 1.0 are the budgets (BUDGET_SHARE * BUDGET_POINTS
# points everywhere spends the doses of the budgets, up to +1 pp nationally),
# the others draw its curve
UNIFORM_POINTS = (0.1, 0.3, 0.5, 1.0, 2.0)


def uniform_name(points: float) -> str:
    """The name of the intervention that raises every county by `points`."""
    return f"uniform_{points:.1f}pp"


# The "boost, then resume declining" variants of an intervention: the change of its
# base is added to the scenario's values of every year (a one-time programme: the
# scenario's decline goes on after it) instead of keeping the intervened values
# as a floor (the freeze of the coverage that the other interventions have).
RESUME_SUFFIX = "_resume"


def resume_name(name: str) -> str:
    """The name of the variant of the intervention `name` that resumes the
    scenario's trend after the one-time change."""
    return f"{name}{RESUME_SUFFIX}"


def with_deltas(intervened: pl.DataFrame, base: pl.DataFrame) -> pl.DataFrame:
    """The rows of an intervention with the change it makes to the coverage and
    the nonmedical exemption rate (the columns of the deltas that
    build_projection_rows adds for the placebo and the resume variants); `base`
    holds the same counties, in the same order, before the intervention."""
    if intervened["fips"].to_list() != base["fips"].to_list():
        raise ValueError("the intervention and its base have other counties")
    return intervened.with_columns(
        mmr_cov_delta=intervened["estimated_mmr_cov"]
        - base["estimated_mmr_cov"],
        nme_delta=intervened["nonmed_exempt_pct"] - base["nonmed_exempt_pct"],
    )


# --- the strategies of the policy figure ------------------------------------------
# At each intensity (a coverage increase of up to +3, +5 or +10 points) every
# strategy treats whole counties (or whole states) until it reaches the same share of
# the residents of the country (SIZE_POP_SHARES, the second is the main one) or the same
# number of counties (PLACES_SHARES), and the uniform comparators spread the doses of the
# benchmark of that size, "the counties with the most cases", over every county. The group
# "n<cases>" is the benchmark of the counties with at least BENCHMARK_MIN_CASES cases in a
# year, whose residents were the budget of the earlier main figure. Script 10 writes the starting rows of the interventions that treat EVERY
# county a strategy could treat (the strategies are composed from their runs,
# outbreak_size.scenario_tables), script 11 runs them.
CAMPAIGN_POINTS = (3, 5, 10)
BENCHMARK_MIN_CASES = 8
# the sizes of the comparison of the same residents: the strategies reach this share of the
# residents of the country (the second is the main one, the others are the supplement)
SIZE_POP_SHARES = (0.05, 0.10, 0.20)
MAIN_RESIDENTS_PERCENT = round(100 * SIZE_POP_SHARES[1])
MAIN_RESIDENTS_GROUP = f"pop{MAIN_RESIDENTS_PERCENT}"
# the shares of the counties of the country that every strategy treats in the
# "same number of counties" comparison (the second is the main one)
PLACES_SHARES = (0.05, 0.10, 0.20)
# the percent of the counties of the main comparison, which also has a uniform comparator
MAIN_PLACES_PERCENT = round(100 * PLACES_SHARES[1])
# counties with a coverage of at least this (2027, baseline scenario) have
# nothing left to gain: no strategy and no benchmark treats them
OPEN_BELOW = 99.0


# How a coverage gain is assumed to change the nonmedical exemption rate (NME) of a
# county, the "exemptions" of an intervention (also the prefix of its name):
#   "link" the NME falls by what the coverage gain implies at the rate of panel b of
#          the policy figure (a ban raises coverage by `slope` points per point of NME
#          it removes), at most to 0: NME falls by gain / slope  (the main design)
#   "prop" the NME falls in proportion to the room left: NME * gain / (100 - coverage)
EXEMPTION_PREFIX = {"link": "link_", "prop": "nme_"}
MAIN_EXEMPTIONS = "link"


def campaign_name(points: int, exemptions: str = MAIN_EXEMPTIONS) -> str:
    """The intervention that raises every county by up to `points` and lowers its
    nonmedical exemption rate as `exemptions` says (see EXEMPTION_PREFIX)."""
    return resume_name(f"{EXEMPTION_PREFIX[exemptions]}improve_all_{points}pp")


def comparator_name(
    points: int,
    min_cases: int = BENCHMARK_MIN_CASES,
    exemptions: str = MAIN_EXEMPTIONS,
    places: int | None = None,
    residents: int | None = None,
) -> str:
    """The uniform comparator of the benchmark of `min_cases` cases at `points` (with
    `places`, of the benchmark that treats that percent of the counties of the country; with
    `residents`, of the benchmark that treats that percent of its residents): it raises every
    open county by the same points, chosen so that it spends the benchmark's doses."""
    if places is not None and residents is not None:
        raise ValueError(
            "a comparator has the size of its places or of its residents, not both"
        )
    size = "" if min_cases == BENCHMARK_MIN_CASES else f"_n{min_cases}"
    if places is not None:
        size = f"_c{places}"
    if residents is not None:
        size = f"_r{residents}"
    return resume_name(
        f"{EXEMPTION_PREFIX[exemptions]}uniform_pp_{points}pp{size}"
    )


def has_uniform(group: str) -> bool:
    """Whether a group of strategies has a uniform comparator: the groups of the same
    residents ("pop<percent>", and the benchmark "n8" of the earlier figure) and the main group of
    the same number of counties ("places_<counties>_<percent>"); the other shares of the counties
    do not."""
    return (
        group == f"n{BENCHMARK_MIN_CASES}"
        or group in {f"pop{round(100 * share)}" for share in SIZE_POP_SHARES}
        or group.endswith(f"_{MAIN_PLACES_PERCENT}")
    )


def _comparators(exemptions):
    """The uniform comparators (every intensity) of the benchmark of the cases, of the main share
    of the residents and of the same number of counties."""
    return [
        comparator_name(k, exemptions=exemptions, **where)
        for where in (
            {},
            {"residents": MAIN_RESIDENTS_PERCENT},
            {"places": MAIN_PLACES_PERCENT},
        )
        for k in CAMPAIGN_POINTS
    ]


def _size_comparators(exemptions):
    """The uniform comparators (every intensity) of the other shares of the residents (the sizes
    of the supplement)."""
    return [
        comparator_name(k, exemptions=exemptions, residents=round(100 * share))
        for share in SIZE_POP_SHARES
        if round(100 * share) != MAIN_RESIDENTS_PERCENT
        for k in CAMPAIGN_POINTS
    ]


# the interventions of the main figure, in every vaccination scenario: the campaigns
# that also lower the exemption rates (MAIN_EXEMPTIONS), and their uniform comparators
MAIN_BASES = [
    *[campaign_name(k, MAIN_EXEMPTIONS) for k in CAMPAIGN_POINTS],
    *_comparators(MAIN_EXEMPTIONS),
]
# the supplement, in the baseline scenario only: the campaigns that lower the exemption
# rates in proportion
PROPORTIONAL_BASES = [campaign_name(k, "prop") for k in CAMPAIGN_POINTS]
# the supplement of the sizes, in the baseline scenario only: the uniform comparators of the
# other shares of the residents
SIZE_BASES = _size_comparators(MAIN_EXEMPTIONS)
# the zero-change placebo: every county is "treated" with a change of 0 (the rows
# of the scenario, unchanged), run like the other interventions in every scenario;
# its cases averted must be exactly 0 (analysis/table_zero_change_placebo.py)
PLACEBO = "placebo_zero"
INTERVENTION_BASES = [
    "no_intervention",
    PLACEBO,
    *MAIN_BASES,
    *PROPORTIONAL_BASES,
    *SIZE_BASES,
]
BASELINE_ONLY_BASES = {*PROPORTIONAL_BASES, *SIZE_BASES}
# the vaccination scenarios of the policy analyses (the baseline first); the
# scenario of universal 95% coverage by 2030 is not one of them: it raises every
# county below 95% before any strategy does
POLICY_SCENARIOS = [
    "baseline",
    "no_change",
    "targeted_worsening",
    "universal_worsening",
    "universal_improvement",
]
# the interventions whose rows are the same in every scenario: nothing changes
# (no_intervention) and the placebo. The others start from the rows of the
# scenario's own 2027 (analysis/10_nme_policy_scenarios.py), so that +5 pp is 5
# points over the scenario's coverage, not over the baseline's
SHARED_BASES = {"no_intervention", PLACEBO}


def runs_of_the_figure(main_only=False):
    """The (intervention, scenario) runs of script 11 that the policy figure reads (not the
    placebo): those of the main figure (the baseline scenario's, with the runs without an
    intervention), or all of them."""
    bases = (
        ["no_intervention", *MAIN_BASES]
        if main_only
        else [b for b in INTERVENTION_BASES if b != PLACEBO]
    )
    return [
        (base, scenario)
        for base in bases
        for scenario in (["baseline"] if main_only else POLICY_SCENARIOS)
        if scenario == "baseline" or base not in BASELINE_ONLY_BASES
    ]


def base_file_name(intervention: str, scenario: str = "baseline") -> str:
    """The file (in outputs/) of the starting rows of an intervention in a
    vaccination scenario."""
    if (
        scenario == "baseline"
        or intervention in SHARED_BASES
        or intervention in BASELINE_ONLY_BASES
    ):
        return f"intervention_base_{intervention}.csv"
    return f"intervention_base_{intervention}__{scenario}.csv"


def costs_file_name(scenario: str = "baseline") -> str:
    """The file (in outputs/) of the dose cost of every county in a
    vaccination scenario."""
    if scenario == "baseline":
        return "intervention_county_costs.csv"
    return f"intervention_county_costs__{scenario}.csv"


def national_dose_budgets(
    cohort, points=BUDGET_POINTS, share=BUDGET_SHARE
) -> dict[int, float]:
    """
    {k: doses} for each k of `points`: the doses that raise the coverage by k
    percentage points among `share` of the nation's kindergarten cohort:
        doses = DOSES_PER_CHILD [doses/child] * (share * cohort [children])
                * k [points] / 100 [points per fraction]
    (outbreak_size.doses.additional_doses). `cohort` is the kindergarten
    cohort of every county.
    """
    children = share * float(np.sum(cohort))
    return {k: float(additional_doses(children, k)) for k in points}


def coverage_gain(coverage, points):
    """The increase in coverage (percentage points) of raising it by `points`,
    kept within 100% (as raise_coverage does)."""
    return np.minimum(points, 100.0 - np.asarray(coverage, dtype=float))


def coverage_gain_to(coverage, level):
    """The increase in coverage (percentage points) of raising it to `level`
    where it is lower."""
    return np.maximum(level - np.asarray(coverage, dtype=float), 0.0)


# --- the choice of the counties of a strategy, and the doses ------------------------


def open_counties(coverage_2027) -> np.ndarray:
    """Which counties can still gain coverage (a 2027 coverage below OPEN_BELOW)."""
    return np.asarray(coverage_2027, dtype=float) < OPEN_BELOW


def max_cases_in_a_year(cases_df: pl.DataFrame, fips: list[str]) -> np.ndarray:
    """The most cases a county had in a single year (0 for a county without
    cases), in the order of `fips`. `cases_df` has one row per county-year
    (columns county, state, fips and cases); a row with no fips gets the
    county's from its name."""
    most = (
        fill_county_fips(cases_df)
        .filter(pl.col("fips").is_not_null() & pl.col("fips").is_in(fips))
        .group_by("fips")
        .agg(max_cases=pl.col("cases").max())
    )
    by_fips = dict(zip(most["fips"], most["max_cases"]))
    return np.array([by_fips.get(f, 0) for f in fips], dtype=float)


def walk_whole_units(units: list, residents: dict, target: float) -> list:
    """
    The units (counties, or states) of a ranked list that a strategy treats to
    reach `target` residents, WHOLE units only: the first units of the list
    (a unit with no residents to treat is skipped) whose residents add up
    closest to `target`, a tie going to fewer units. This is the rule "take
    whole units in rank order and stop at the unit that crosses the target
    only if taking it lands closer to the target than stopping just before it".
    `residents[unit]` are the residents the strategy treats in a unit.
    """
    kept = [u for u in units if residents[u] > 0]
    if not kept:
        return []
    total = np.cumsum([residents[u] for u in kept], dtype=float)
    return kept[: int(np.argmin(np.abs(total - target))) + 1]


def fill_last_state(
    units, by_state, target, county_list, states_of, by_county
):
    """
    The states and counties a state strategy treats: whole states of the ranked
    list `units` while they fit under `target`, then, in the first state that
    would cross it, that state's treatable counties in the order of `county_list`
    (the strategy's own county ranking) until what is treated adds up closest to
    `target`. Returns (whole states, counties of the last state).
    `states_of` {fips: state}; `by_state` and `by_county` what each treats.
    """
    whole, total = [], 0.0
    for state in units:
        if by_state[state] <= 0:
            continue
        if total + by_state[state] > target:
            rest = [
                f
                for f in county_list
                if states_of[f] == state and by_county[f] > 0
            ]
            reached = total + np.cumsum(
                [by_county[f] for f in rest], dtype=float
            )
            # the number of counties (0 to all) whose total is closest to the target
            distance = np.abs(np.concatenate([[total], reached]) - target)
            return whole, rest[: int(np.argmin(distance))]
        whole.append(state)
        total += by_state[state]
    return whole, []


def select_strategies(
    county_lists: dict,
    state_lists: dict,
    fips: list,
    states,
    measure,
    target: float,
    state_county_lists: dict | None = None,
) -> dict:
    """
    {strategy: share of every county that it treats (0 or 1)}: each strategy
    walks its own ranked list (`county_lists`: {name: fips}; `state_lists`:
    {name: states}) over WHOLE units until what it treats adds up closest to
    `target` (`walk_whole_units`). `measure` (one value per county of `fips`,
    in this order) is what the target counts in each county that can be
    treated: its residents, or 1 for the same number of counties (0 where the
    county cannot be treated); a state treats its treatable counties. A state
    strategy with a county list in `state_county_lists` ({state strategy: fips})
    treats whole states and then, in the state that would cross the target, that
    state's counties in the order of the list (`fill_last_state`), so that it reaches
    the target like the county strategies; without one it treats whole states only.
    """
    states = np.asarray(states)
    measure = np.asarray(measure, dtype=float)
    index = {f: i for i, f in enumerate(fips)}
    by_county = dict(zip(fips, measure))
    by_state = {
        s: float(measure[states == s].sum()) for s in np.unique(states)
    }
    shares = {}
    for name, units in county_lists.items():
        share = np.zeros(len(fips))
        for unit in walk_whole_units(units, by_county, target):
            share[index[unit]] = 1.0
        shares[name] = share
    states_of = dict(zip(fips, states))
    for name, units in state_lists.items():
        share = np.zeros(len(fips))
        if state_county_lists and name in state_county_lists:
            whole, counties = fill_last_state(
                units,
                by_state,
                target,
                state_county_lists[name],
                states_of,
                by_county,
            )
            for county in counties:
                share[index[county]] = 1.0
        else:
            whole = walk_whole_units(units, by_state, target)
        for state in whole:
            share[(states == state) & (measure > 0)] = 1.0
        shares[name] = share
    return shares


def state_risk_order(
    state_risk: pl.DataFrame, state_population: dict, per_person: bool = False
) -> list[str]:
    """The states, the highest risk first (ties by state): by the paper's rank
    of the expected cases (`unconditioned_risk_rank`), or with `per_person` by
    the expected cases per resident (mean_unconditioned_projection divided by
    the state's population, `state_population` {state: residents})."""
    table = state_risk.filter(pl.col("state").is_in(list(state_population)))
    if per_person:
        table = table.with_columns(
            key=pl.col("mean_unconditioned_projection")
            / pl.col("state").replace_strict(
                state_population, return_dtype=pl.Float64
            )
        )
    else:
        table = table.with_columns(key=pl.col("unconditioned_risk_rank"))
    return table.sort(["key", "state"], descending=[True, False])[
        "state"
    ].to_list()


def resume_doses(cohort, coverage_by_year, delta) -> np.ndarray:
    """
    The doses of a "boost, then resume declining" campaign, (n_years, n_counties):
    in each year the cohort of a county gets the coverage gain
    min(coverage + delta, 100) - coverage, with `coverage_by_year` (n_years,
    n_counties) the scenario's coverage (percent) and `delta` (n_counties) the
    campaign's change of the coverage of 2027 (points):
        doses = 2 [doses/child] * cohort [children] * gain [points] / 100
    """
    coverage = np.asarray(coverage_by_year, dtype=float)
    gain = (
        np.minimum(coverage + np.asarray(delta, dtype=float)[None, :], 100.0)
        - coverage
    )
    return additional_doses(np.asarray(cohort, dtype=float)[None, :], gain)


def solve_uniform_pp(cohort, coverage_by_year, is_open, target_doses) -> float:
    """
    The points `u` (the same in every open county, each limited to its room
    100 - coverage of 2027) whose campaign spends `target_doses` over all the
    years (`resume_doses`): the uniform comparator that spends the benchmark's
    doses. The doses increase continuously with `u`.
    """
    coverage = np.asarray(coverage_by_year, dtype=float)
    is_open = np.asarray(is_open, dtype=bool)

    def spent(points):
        delta = np.where(is_open, coverage_gain(coverage[0], points), 0.0)
        return float(resume_doses(cohort, coverage, delta).sum())

    if target_doses <= 0:
        return 0.0
    if target_doses > spent(100.0):
        raise ValueError("the open counties cannot take that many doses")
    return float(
        brentq(lambda u: spent(u) - target_doses, 0.0, 100.0, xtol=1e-12)
    )


def linked_nme_delta(nme, coverage_gain_points, slope) -> np.ndarray:
    """
    The change of the nonmedical exemption rate (points, <= 0) that a coverage gain
    implies at the rate of a ban (panel b of the policy figure): removing a point of
    NME raises the coverage by `slope` points, so a gain of `g` points comes with
    an NME that is lower by g / slope, at most to 0 (a county cannot lose more
    exemptions than it has).
    """
    gain = np.maximum(np.asarray(coverage_gain_points, dtype=float), 0.0)
    return -np.minimum(np.asarray(nme, dtype=float), gain / slope)


def proportional_nme_delta(coverage, nme, coverage_gain_points) -> np.ndarray:
    """
    The change of the nonmedical exemption rate (points, <= 0) when the
    coverage rises by `coverage_gain_points`, in proportion: a county whose
    coverage rises over a share of the way to 100% loses the same share of its
    exemptions,
        NME_new = NME * (1 - gain / (100 - coverage)),  0/0 = 0.
    """
    room = 100.0 - np.asarray(coverage, dtype=float)
    gain = np.asarray(coverage_gain_points, dtype=float)
    share = np.divide(gain, room, out=np.zeros_like(gain), where=room > 0)
    return -np.asarray(nme, dtype=float) * np.minimum(share, 1.0)


def resume_base(rows, cov_delta, applied, nme_delta=None) -> pl.DataFrame:
    """The starting rows of a "boost, then resume declining" intervention from
    the scenario's rows of 2027: the coverage raised by `cov_delta` (points, one
    per county, kept within 0-100), the exemption rate changed by `nme_delta`,
    `applied` (booleans) the treated counties, and the changes in mmr_cov_delta
    and nme_delta (`with_deltas`)."""
    cov_delta = np.asarray(cov_delta, dtype=float)
    nme_delta = (
        np.zeros(rows.height)
        if nme_delta is None
        else np.asarray(nme_delta, dtype=float)
    )
    intervened = rows.with_columns(
        estimated_mmr_cov=(
            pl.col("estimated_mmr_cov") + pl.Series(cov_delta)
        ).clip(0.0, 100.0),
        nonmed_exempt_pct=(
            pl.col("nonmed_exempt_pct") + pl.Series(nme_delta)
        ).clip(0.0, 100.0),
        intervention_applied=pl.Series(np.asarray(applied, dtype=bool)),
    )
    return with_deltas(intervened, rows)


def lowest_coverage_order(base_df: pl.DataFrame) -> list[str]:
    """The fips of all counties, the lowest coverage first (ties by fips)."""
    return base_df.sort(["estimated_mmr_cov", "fips"])["fips"].to_list()


def risk_county_order(
    county_risk: pl.DataFrame,
    base_df: pl.DataFrame,
    banned_states: list[str],
    rank_column: str = "unconditioned_count_rank",
    ban_eligible_only: bool = True,
) -> list[str]:
    """The fips of the counties a ban can change (not in a state with a ban,
    nonmedical exemption rate above 0), the highest `rank_column` first
    (`unconditioned_count_rank`: expected cases; `unconditioned_incidence_rank`:
    expected cases per person; the ranks run from the lowest risk to the
    highest; ties by fips). With `ban_eligible_only=False`: every county (the
    list of a vaccination campaign)."""
    eligible = county_risk.join(
        base_df.select(["fips", "state", "nonmed_exempt_pct"]),
        on="fips",
        how="inner",
    )
    if ban_eligible_only:
        eligible = eligible.filter(
            ~pl.col("state").is_in(banned_states)
            & (pl.col("nonmed_exempt_pct") > 0)
        )
    return eligible.sort([rank_column, "fips"], descending=[True, False])[
        "fips"
    ].to_list()


def risk_state_order(
    state_risk: pl.DataFrame, base_df: pl.DataFrame, banned_states: list[str]
) -> list[str]:
    """The states a ban can change (`states_with_exemptions`), the highest
    `unconditioned_risk_rank` first (ties by state)."""
    eligible = states_with_exemptions(base_df, banned_states)
    return (
        state_risk.filter(pl.col("state").is_in(eligible))
        .sort(["unconditioned_risk_rank", "state"], descending=[True, False])[
            "state"
        ]
        .to_list()
    )


def nme_state_order(
    base_df: pl.DataFrame, banned_states: list[str]
) -> list[str]:
    """The states without a ban, the highest nonmedical exemption rate first
    (`top_exemption_states`, ties by state)."""
    ordered = top_exemption_states(base_df, base_df["state"].n_unique())
    return [state for state in ordered if state not in banned_states]


def nme_county_order(
    base_df: pl.DataFrame, banned_states: list[str]
) -> list[str]:
    """The fips of the counties a ban can change (not in a state with a ban,
    nonmedical exemption rate above 0), the highest exemption rate first (ties
    by fips). Observed data only: no model is used to choose the counties."""
    return (
        base_df.filter(
            ~pl.col("state").is_in(banned_states)
            & (pl.col("nonmed_exempt_pct") > 0)
        )
        .sort(["nonmed_exempt_pct", "fips"], descending=[True, False])["fips"]
        .to_list()
    )


def fill_county_fips(cases_df: pl.DataFrame) -> pl.DataFrame:
    """`cases_df` (one row per county-year, columns county, state, fips)
    with the missing fips taken from the county's name (null where the name
    is not one county: several counties, a region, a typo)."""
    addfips = AddFIPS()
    return cases_df.with_columns(
        fips=pl.when(pl.col("fips").is_null())
        .then(
            pl.struct(["county", "state"]).map_elements(
                lambda row: addfips.get_county_fips(
                    row["county"], row["state"]
                ),
                return_dtype=pl.String,
            )
        )
        .otherwise(pl.col("fips"))
    )


def previous_outbreak_order(
    cases_df: pl.DataFrame,
    fips: list[str],
    min_cases: int = 3,
    population: dict[str, float] | None = None,
) -> list[str]:
    """The fips (of `fips`) of the counties that had at least `min_cases`
    cases in a single year, the highest number of cases in a year first (ties
    by fips); with `population` ({fips: people}) the highest number of cases
    in a year per person first. `cases_df` has one row per county-year
    (columns county, state, fips and cases); a row with no fips gets the
    county's from its name."""
    counties = (
        fill_county_fips(cases_df)
        .filter(pl.col("fips").is_not_null() & pl.col("fips").is_in(fips))
        .group_by("fips")
        .agg(max_cases=pl.col("cases").max())
        .filter(pl.col("max_cases") >= min_cases)
    )
    if population is not None:
        counties = counties.with_columns(
            key=pl.col("max_cases")
            / pl.col("fips").replace_strict(
                population, return_dtype=pl.Float64
            )
        )
    else:
        counties = counties.with_columns(key=pl.col("max_cases"))
    return counties.sort(["key", "fips"], descending=[True, False])[
        "fips"
    ].to_list()


def walk_ranked_list(
    units: list, cost: dict, budget: float, whole_units: bool
) -> tuple[dict, float]:
    """
    Spend `budget` (doses) down the ranked list `units` (the first one is
    treated first); `cost[unit]` is the doses to treat a unit. Returns
    ({unit: share treated}, doses spent). A unit that costs nothing is
    skipped. A unit is treated whole while the budget lasts; the first one
    that does not fit is treated in part (the share the doses left pay for),
    or not at all if `whole_units` (a state ban is whole), and the walk stops.
    The list may run out before the budget: the doses spent are then less.
    """
    shares: dict = {}
    spent = 0.0
    for unit in units:
        unit_cost = cost[unit]
        if unit_cost <= 0:
            continue
        if spent + unit_cost <= budget:
            shares[unit] = 1.0
            spent += unit_cost
        else:
            if not whole_units and budget > spent:
                shares[unit] = (budget - spent) / unit_cost
                spent = budget
            break
    return shares, spent


def raise_to(
    base_df: pl.DataFrame, target: pl.Expr, level: float
) -> pl.DataFrame:
    """
    The intervention that raises the coverage of the targeted counties to
    `level` percent where it is lower. `target` is a boolean expression of
    the rows of `base_df`; the result marks the targeted rows in
    intervention_applied.
    """
    return base_df.with_columns(
        [
            pl.when(target)
            .then(
                pl.max_horizontal(pl.col("estimated_mmr_cov"), pl.lit(level))
            )
            .otherwise(pl.col("estimated_mmr_cov"))
            .alias("estimated_mmr_cov"),
            target.alias("intervention_applied"),
        ]
    )


def raise_coverage(
    base_df: pl.DataFrame, target: pl.Expr, points: float
) -> pl.DataFrame:
    """
    The intervention that raises the coverage of the targeted counties by
    `points` percentage points (kept within 0-100). `target` is a boolean
    expression of the rows of `base_df`; the result marks the targeted rows
    in intervention_applied.
    """
    return base_df.with_columns(
        [
            pl.when(target)
            .then((pl.col("estimated_mmr_cov") + points).clip(0.0, 100.0))
            .otherwise(pl.col("estimated_mmr_cov"))
            .alias("estimated_mmr_cov"),
            target.alias("intervention_applied"),
        ]
    )


def change_summary(
    df_after: pl.DataFrame, base_df: pl.DataFrame, by_state: bool
) -> pl.DataFrame:
    """
    How an intervention changed the counties it was applied to, from the
    baseline `base_df` to `df_after` (which has intervention_applied): the
    number of counties, their average baseline exemption rate and coverage,
    the average change of each and the smallest and largest coverage change.
    One row per state if `by_state` (the state with the largest average
    coverage change first), else one row for all.
    """
    changes = (
        df_after.join(
            base_df.select(
                [
                    "fips",
                    pl.col("estimated_mmr_cov").alias("baseline_cov"),
                    pl.col("nonmed_exempt_pct").alias("baseline_nme"),
                ]
            ),
            on="fips",
            how="left",
            maintain_order="left",
        )
        .with_columns(
            [
                (pl.col("estimated_mmr_cov") - pl.col("baseline_cov")).alias(
                    "cov_change"
                ),
                (pl.col("nonmed_exempt_pct") - pl.col("baseline_nme")).alias(
                    "nme_change"
                ),
            ]
        )
        .filter(pl.col("intervention_applied"))
    )
    columns = [
        pl.len().alias("n_counties"),
        pl.col("baseline_nme").mean().alias("avg_baseline_nme"),
        pl.col("baseline_cov").mean().alias("avg_baseline_cov"),
        pl.col("nme_change").mean().alias("avg_nme_change"),
        pl.col("cov_change").mean().alias("avg_cov_change"),
        pl.col("cov_change").min().alias("min_cov_change"),
        pl.col("cov_change").max().alias("max_cov_change"),
    ]
    if by_state:
        summary = changes.group_by("state").agg(columns)
    else:
        summary = changes.select(columns)
    return summary.sort("avg_cov_change", descending=True)
