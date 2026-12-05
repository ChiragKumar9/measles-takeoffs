"""
The interventions of the policy analyses (see 11_run_nme_policy_analyses.py,
which runs the model on them, and figure_nonmedical_exemption_policy_interventions.py,
which composes the strategies from them).

At each intensity (a coverage increase of up to +3, +5 or +10 points) every
strategy treats whole counties (or whole states) of its own ranked list until it
reaches the same share of the residents of the country (5%, 10% (the main one) or
20%) or treats the same number of open counties (open: a coverage below 99% in the
baseline scenario's 2027); the group "n8", the open counties with at least 8 cases
in a year, is the benchmark of the earlier main figure. The uniform comparators spend
the doses of the strategy "counties with cases" of a group over every open county. A campaign is a
one-time boost that the scenario's trend then continues from ("resume": every year
the county's coverage is the scenario's plus the boost, up to 100%). Instead of one
run of the model for every strategy, each run treats EVERY county a strategy could
treat; a strategy that treats some of them takes their draws from the run and the
others' from the run without an intervention (outbreak_size.scenario_tables). This
script writes:
  - the starting rows of every intervention (intervention_base_<name>.csv; a campaign also
    lowers the exemption rates with the coverage, see interventions.EXEMPTION_PREFIX; the rows
    of the scenario's own 2027, so +5 pp is 5 points over that scenario's coverage:
    intervention_base_<name>__<scenario>.csv, see interventions.base_file_name). A
    file whose contents do not change is not rewritten (script 11 skips the runs
    that are newer than their base);
  - the kindergarten cohort and the coverage of every county (intervention_county_costs.csv);
  - the ranked list of every strategy (intervention_strategy_orders.csv, from the
    baseline scenario's risk) and the counties each strategy treats at each
    benchmark size (intervention_strategy_shares.csv);
  - the doses, children, residents and counties of every strategy by scenario,
    intensity and year (intervention_strategy_doses.csv).
"""

import os

import numpy as np
import polars as pl

from outbreak_size.doses import DOSES_PER_CHILD, kindergarten_cohorts
from outbreak_size.interventions import (
    BENCHMARK_MIN_CASES,
    CAMPAIGN_POINTS,
    MAIN_EXEMPTIONS,
    MAIN_PLACES_PERCENT,
    MAIN_RESIDENTS_GROUP,
    MAIN_RESIDENTS_PERCENT,
    PLACES_SHARES,
    POLICY_SCENARIOS,
    SIZE_POP_SHARES,
    STATES_WITH_BANS,
    base_file_name,
    campaign_name,
    comparator_name,
    costs_file_name,
    coverage_change_fit,
    coverage_gain,
    linked_nme_delta,
    lowest_coverage_order,
    max_cases_in_a_year,
    nme_county_order,
    open_counties,
    proportional_nme_delta,
    raise_coverage,
    resume_base,
    resume_doses,
    risk_county_order,
    select_strategies,
    solve_uniform_pp,
    state_coverage_changes,
    state_risk_order,
    top_exemption_states,
    with_deltas,
)
from outbreak_size.utils import CENSUS_CACHE_PATH, CensusCache

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)
YEARS = [2027, 2028, 2029, 2030]


def write_if_changed(df, path):
    """Write `df` to `path` unless the file already has exactly these contents
    (then its modification time, which script 11 compares, stays). Returns
    whether the file was written."""
    contents = df.write_csv().encode()
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() == contents:
                return False
    with open(path, "wb") as f:
        f.write(contents)
    return True


def save_intervention(df, name, scenario="baseline"):
    """Write an intervention's rows (those of `scenario`, see base_file_name)
    and say whether the file changed and how many counties it treats."""
    file_name = base_file_name(name, scenario)
    changed = write_if_changed(df, os.path.join(output_dir, file_name))
    print(
        f"{'Saved' if changed else 'Unchanged'} {file_name} "
        f"({df.filter(pl.col('intervention_applied')).height} treated counties)"
    )


def read_scenario_rows(scenario, fips):
    """The projection rows of a scenario in each year, in the order of `fips`
    (one row per county: the order the model was fitted in)."""
    rows = {}
    for year in YEARS:
        rows[year] = pl.read_csv(
            os.path.join(
                output_dir, f"projection_dataset_{scenario}_{year}.csv"
            ),
            schema_overrides={"fips": pl.String},
        )
        if rows[year]["fips"].to_list() != fips:
            raise ValueError(
                f"{scenario} {year} has other counties than the baseline"
            )
    return rows


if __name__ == "__main__":
    base_df = pl.read_csv(
        os.path.join(output_dir, "projection_dataset_baseline_2027.csv"),
        schema_overrides={"fips": pl.String},
    )
    fips = base_df["fips"].to_list()
    states = base_df["state"].to_numpy()
    pop = base_df["pop"].to_numpy().astype(float)
    cohort = np.asarray(
        kindergarten_cohorts(
            fips,
            base_df["pop"].to_list(),
            2027,
            CensusCache(CENSUS_CACHE_PATH),
        )
    )

    # -------------------------------------------------------------------------
    # The benchmark, and the places each strategy treats (fixed from the baseline
    # scenario's rows of 2027 and used in every scenario)
    # -------------------------------------------------------------------------
    is_open = open_counties(base_df["estimated_mmr_cov"].to_numpy())
    print(
        f"\nOpen counties (coverage below 99% in 2027): {is_open.sum()} of {len(fips)}"
    )
    cases = pl.read_csv(
        os.path.join(
            data_dir, "raw_merged_outbreaks_vaccinations_with_2026.csv"
        ),
        schema_overrides={"fips": pl.String},
    )
    most_cases = max_cases_in_a_year(cases, fips)
    benchmarks = {
        BENCHMARK_MIN_CASES: is_open & (most_cases >= BENCHMARK_MIN_CASES)
    }
    residents_open = pop * is_open
    for n, mask in benchmarks.items():
        print(
            f"Benchmark of >= {n} cases in a year: {mask.sum()} open counties, "
            f"{pop[mask].sum():,.0f} residents ({100 * pop[mask].sum() / pop.sum():.1f}% of the country)"
        )

    county_risk = pl.read_csv(
        os.path.join(output_dir, "assembled_projection_results.csv"),
        schema_overrides={"fips": pl.String},
    ).filter(pl.col("type") == "projection")
    state_risk = pl.read_csv(
        os.path.join(output_dir, "state_assembled_projection_results.csv")
    ).filter(pl.col("type") == "projection")
    state_population = {
        s: float(pop[states == s].sum()) for s in np.unique(states)
    }
    # counties with at least one case in a year, the highest count in a year first
    # (the benchmark of any size is the start of this list); counties with the
    # same count are ordered by their coverage in 2027 (the lowest first), then by fips
    coverage_2027 = base_df["estimated_mmr_cov"].to_numpy()
    with_cases = sorted(
        (i for i in range(len(fips)) if most_cases[i] >= 1),
        key=lambda i: (-most_cases[i], coverage_2027[i], fips[i]),
    )
    county_lists = {
        "counties_with_cases": [fips[i] for i in with_cases],
        "lowest_coverage": lowest_coverage_order(base_df),
        "highest_nme_counties": nme_county_order(base_df, []),
        "highest_risk_counties": risk_county_order(
            county_risk, base_df, [], ban_eligible_only=False
        ),
        "highest_risk_counties_per_person": risk_county_order(
            county_risk,
            base_df,
            [],
            "unconditioned_incidence_rank",
            ban_eligible_only=False,
        ),
    }
    state_lists = {
        "highest_nme_states": top_exemption_states(
            base_df, len(state_population)
        ),
        "highest_risk_states": state_risk_order(state_risk, state_population),
        "highest_risk_states_per_person": state_risk_order(
            state_risk, state_population, per_person=True
        ),
    }
    pl.concat(
        [
            pl.DataFrame(
                {
                    "strategy": [name] * len(units),
                    "rank": list(range(1, len(units) + 1)),
                    "unit": units,
                }
            )
            for name, units in {**county_lists, **state_lists}.items()
        ]
    ).write_csv(os.path.join(output_dir, "intervention_strategy_orders.csv"))
    print("Saved intervention_strategy_orders.csv")

    # the groups of strategies: each strategy reaches the residents of the
    # benchmark of its size (people-matched, "n<cases>"), or a share of the residents of the
    # country (people-matched, "pop<percent>": 5%, 10% (the main one) and 20%), or treats the same
    # number of open counties (places-matched, "places_<counties>": 5%, 10%
    # (the main one) and 20% of the counties of the country)
    GROUPS = {
        f"n{n}": (residents_open, float(pop[benchmarks[n]].sum()))
        for n in benchmarks
    }
    for (
        share_of_residents
    ) in SIZE_POP_SHARES:  # 5%, 10% (the main one) and 20% of US residents
        GROUPS[f"pop{round(100 * share_of_residents)}"] = (
            residents_open,
            share_of_residents * float(pop.sum()),
        )
    for share_of_counties in PLACES_SHARES:
        n_places = round(share_of_counties * len(fips))
        GROUPS[f"places_{n_places}_{round(100 * share_of_counties)}"] = (
            is_open.astype(float),
            float(n_places),
        )
    places_main = (
        f"places_{round(PLACES_SHARES[1] * len(fips))}_{MAIN_PLACES_PERCENT}"
    )
    # a state strategy treats whole states and then, in the state that would cross
    # the target, the counties of the matching county ranking (see select_strategies)
    state_county_lists = {
        "highest_nme_states": county_lists["highest_nme_counties"],
        "highest_risk_states": county_lists["highest_risk_counties"],
        "highest_risk_states_per_person": county_lists[
            "highest_risk_counties_per_person"
        ],
    }
    shares = {
        group: select_strategies(
            county_lists,
            state_lists,
            fips,
            states,
            measure,
            target,
            state_county_lists,
        )
        for group, (measure, target) in GROUPS.items()
    }
    main_group = MAIN_RESIDENTS_GROUP
    benchmark_group = f"n{BENCHMARK_MIN_CASES}"
    # the benchmark's own list reaches its residents exactly
    assert np.array_equal(
        shares[benchmark_group]["counties_with_cases"] > 0,
        benchmarks[BENCHMARK_MIN_CASES],
    )
    pl.concat(
        [
            pl.DataFrame({"fips": fips, "share": share})
            .filter(pl.col("share") > 0)
            .with_columns(group=pl.lit(group), strategy=pl.lit(name))
            for group, by_strategy in shares.items()
            for name, share in by_strategy.items()
        ]
    ).select("group", "strategy", "fips", "share").write_csv(
        os.path.join(output_dir, "intervention_strategy_shares.csv")
    )
    print("Saved intervention_strategy_shares.csv")
    print(
        f"\n{'group':14s} {'strategy':34s} {'counties':>8s} {'residents':>12s} {'% of target':>11s}"
    )
    for group, (measure, target) in GROUPS.items():
        for name, share in shares[group].items():
            reached = float((share * measure).sum())
            print(
                f"{group:14s} {name:34s} {int((share > 0).sum()):8d} "
                f"{float((share * pop).sum()):12,.0f} {100 * reached / target:10.1f}%"
            )
            # the whole-county prefix closest to the target is within half of
            # the county that straddles it, at most half of the largest one,
            # unless the list ran out of counties to treat
            listed = {
                f
                for f in county_lists.get(
                    name, state_county_lists.get(name, [])
                )
                if measure[fips.index(f)] > 0
            }
            if (name in county_lists or name in state_county_lists) and len(
                listed
            ) > (share > 0).sum():
                assert abs(reached - target) <= 0.5 * measure.max(), (
                    group,
                    name,
                    reached,
                    target,
                )

    # -------------------------------------------------------------------------
    # The interventions of every scenario, from that scenario's own rows
    # -------------------------------------------------------------------------
    # the cohort and the coverage of the counties (what the figure needs of them)
    base_df.select("fips", "state", "county").with_columns(
        kindergarten_cohort=pl.Series(cohort),
        estimated_mmr_cov=base_df["estimated_mmr_cov"],
        nonmed_exempt_pct=base_df["nonmed_exempt_pct"],
    ).write_csv(os.path.join(output_dir, costs_file_name()))
    print(f"Saved {costs_file_name()}")

    # how much a coverage gain lowers the exemption rate: the Theil-Sen line of panel b of
    # the policy figure (the coverage change one year after the ban of each of the four
    # states on the county's NME rate before it); a ban that removes a point of NME raises
    # the coverage by `slope` points, so a gain of g points comes with g / slope points
    # fewer exemptions (interventions.linked_nme_delta). The values the imputation filled
    # in are left out, as in the figure
    vaccinations = pl.read_csv(
        os.path.join(data_dir, "processed_vaccinations_data.csv"),
        schema_overrides={
            "fips": pl.String,
            "estimated_mmr_cov": pl.Float64,
            "nonmed_exempt_pct": pl.Float64,
        },
    ).filter(~pl.col("_is_imputed"))
    ban_changes = pl.concat(
        [
            state_coverage_changes(vaccinations, state, ban_year)
            for state, ban_year in STATES_WITH_BANS.items()
        ]
    )
    slope, intercept, slope_low, slope_high = (
        float(x)
        for x in coverage_change_fit(
            ban_changes, "estimated_mmr_cov_change_1yr"
        )
    )
    print(
        f"\nBan line (panel b, one year after): coverage change = {slope:.3f} * NME + "
        f"{intercept:.3f} (slope 95% CI {slope_low:.3f} to {slope_high:.3f}): "
        f"a coverage gain of g points lowers the NME by g / {slope:.3f}"
    )
    pl.DataFrame(
        {
            "slope": [slope],
            "intercept": [intercept],
            "slope_low": [slope_low],
            "slope_high": [slope_high],
            "ban_counties": [ban_changes.height],
        }
    ).write_csv(os.path.join(output_dir, "intervention_exemption_link.csv"))

    # nothing changes, and the zero-change placebo (every county treated with a
    # change of 0): the same in every scenario
    save_intervention(
        base_df.with_columns(intervention_applied=pl.lit(False)),
        "no_intervention",
    )
    everyone = pl.lit(True)
    save_intervention(
        with_deltas(raise_coverage(base_df, everyone, 0.0), base_df),
        "placebo_zero",
    )

    dose_rows = []

    def add_dose_rows(
        scenario, group, strategy, points, share, delta, coverage
    ):
        doses = (resume_doses(cohort, coverage, delta) * share[None, :]).sum(
            axis=1
        )
        for year, d in zip(YEARS, doses):
            dose_rows.append(
                dict(
                    vaccination_scenario=scenario,
                    group=group,
                    strategy=strategy,
                    intensity_pp=points,
                    year=year,
                    doses=float(d),
                    children_vaccinated=float(d) / DOSES_PER_CHILD,
                    residents_treated=float((share * pop).sum()),
                    counties_treated=int((share > 0).sum()),
                )
            )

    for scenario in POLICY_SCENARIOS:
        rows = read_scenario_rows(scenario, fips)
        df27 = rows[2027]
        coverage = np.stack(
            [rows[y]["estimated_mmr_cov"].to_numpy() for y in YEARS]
        )
        nme27 = df27["nonmed_exempt_pct"].to_numpy()
        baseline_run = scenario == "baseline"
        everyone_applied = np.ones(len(fips), dtype=bool)
        # the groups whose strategies this scenario's runs serve: the main one in
        # every scenario, the others in the baseline scenario only
        groups = list(GROUPS) if baseline_run else [main_group]
        for points in CAMPAIGN_POINTS:
            gain = coverage_gain(
                coverage[0], points
            )  # every county, up to +points
            # the main campaign: the coverage rises and the exemptions fall with it at
            # the rate of a ban; in the baseline scenario also the supplement: the
            # exemptions in proportion
            save_intervention(
                resume_base(
                    df27,
                    gain,
                    everyone_applied,
                    linked_nme_delta(nme27, gain, slope),
                ),
                campaign_name(points, MAIN_EXEMPTIONS),
                scenario,
            )
            if baseline_run:
                save_intervention(
                    resume_base(
                        df27,
                        gain,
                        everyone_applied,
                        proportional_nme_delta(coverage[0], nme27, gain),
                    ),
                    campaign_name(points, "prop"),
                    scenario,
                )
            for group in groups:
                for name, share in shares[group].items():
                    add_dose_rows(
                        scenario, group, name, points, share, gain, coverage
                    )
                # every open county raised in full (the "All counties" of the figure)
                add_dose_rows(
                    scenario,
                    group,
                    "all_counties",
                    points,
                    is_open.astype(float),
                    gain,
                    coverage,
                )
            # the uniform comparators spend the doses of each benchmark's strategy
            # "counties with cases" in this scenario: the main benchmark and the
            # benchmark of the same number of counties
            matches = [
                (
                    benchmark_group,
                    benchmarks[BENCHMARK_MIN_CASES],
                    dict(min_cases=BENCHMARK_MIN_CASES),
                ),
                (
                    places_main,
                    shares[places_main]["counties_with_cases"] > 0,
                    dict(places=MAIN_PLACES_PERCENT),
                ),
            ]
            # the shares of the residents: the main one in every scenario, the others in the baseline scenario
            for share_of_residents in SIZE_POP_SHARES:
                pct = round(100 * share_of_residents)
                if baseline_run or pct == MAIN_RESIDENTS_PERCENT:
                    matches.append(
                        (
                            f"pop{pct}",
                            shares[f"pop{pct}"]["counties_with_cases"] > 0,
                            dict(residents=pct),
                        )
                    )
            for group, mask, naming in matches:
                spent = float(
                    resume_doses(cohort, coverage, gain * mask).sum()
                )
                u = solve_uniform_pp(cohort, coverage, is_open, spent)
                d = np.where(
                    is_open, coverage_gain(coverage[0], u), 0.0
                )  # the same points in every open county
                check = float(resume_doses(cohort, coverage, d).sum())
                assert abs(check - spent) <= 1e-6 * spent, (
                    scenario,
                    points,
                    group,
                    check,
                    spent,
                )
                save_intervention(
                    resume_base(
                        df27, d, is_open, linked_nme_delta(nme27, d, slope)
                    ),
                    comparator_name(
                        points, exemptions=MAIN_EXEMPTIONS, **naming
                    ),
                    scenario,
                )
                add_dose_rows(
                    scenario,
                    group,
                    "uniform",
                    points,
                    is_open.astype(float),
                    d,
                    coverage,
                )
                print(
                    f"{scenario:20s} +{points:2d} pp, benchmark {group:14s}: "
                    f"{spent:12,.0f} doses over {YEARS[0]}-{YEARS[-1]}; uniform = "
                    f"{u:.3f} pp in every open county"
                )

    table = pl.DataFrame(dose_rows).sort(
        ["vaccination_scenario", "group", "strategy", "intensity_pp", "year"]
    )
    table.write_csv(
        os.path.join(output_dir, "intervention_strategy_doses.csv")
    )
    print("Saved intervention_strategy_doses.csv")
    summary = (
        table.filter(
            (pl.col("vaccination_scenario") == "baseline")
            & (pl.col("group") == main_group)
        )
        .group_by("strategy", "intensity_pp", maintain_order=True)
        .agg(
            pl.col("doses").sum().alias("doses_2027_2030"),
            pl.col("residents_treated").first(),
            pl.col("counties_treated").first(),
        )
        .sort(["intensity_pp", "strategy"])
    )
    print(f"\nBaseline scenario, the strategies of {main_group}:")
    print(summary)
