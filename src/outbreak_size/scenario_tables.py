"""
The supplemental tables of the future projections: for each vaccination
scenario (and intervention) and year, the expected cases with importations,
their percent change against the baseline, and the risk percentiles of the
counties and states (see analysis/figure_validation_and_risk_projections.py
and analysis/figure_nonmedical_exemption_policy_interventions.py, which load
the posterior draws, call these functions and write the tables).

The draws are jax arrays of shape (n_draws, n_counties); call
numpyro.enable_x64() first, as the scripts do, to compute in double precision.
The tables are built one year at a time and the draws freed after each use,
because they are large.
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import polars as pl

from outbreak_size.doses import additional_doses
from outbreak_size.ranking import risk_percentile
from outbreak_size.validation import require_same_fips


def importation_for_year(
    importation_samples, importation_count_samples
) -> Callable[[int], Any]:
    """
    `year -> (probability, counts)`: the importation draws of a year, each
    (n_draws, n_counties). `importation_samples` is either a function of the
    year (outbreak_size.future_seeding.FutureSeeding: the seeding differs by
    year) and `importation_count_samples` is then not used, or the two arrays
    of the probabilities and the expected imports, the same in every year.
    """
    if callable(importation_samples):
        return importation_samples
    return lambda year: (importation_samples, importation_count_samples)


def cases_with_importations(predictions, probability, counts):
    """
    The expected cases of each county in each draw: the outbreak cases the
    model predicts if there is an importation, times the probability of one,
    plus the importations themselves. All the arrays are (n_draws,
    n_counties).
    """
    return predictions * probability + counts


def percent_change(intervention, baseline):
    """The percent change from `baseline` to `intervention` cases (0 where
    the baseline has no cases)."""
    return jnp.where(
        baseline > 0, ((intervention - baseline) / baseline) * 100, 0.0
    )


def _quantiles_by_column(samples, percents):
    """
    The percentiles `percents` (0 to 100) of each column of the numpy array
    `samples` (n_draws, n_units): row i of the result is the percentile
    percents[i] of every unit.

    The same numbers as jnp.percentile(samples, p, axis=0) gives, bit for bit:
    the linear interpolation between the two nearest order statistics, with the
    weights and the fused multiply-add that XLA uses on the CPU. It takes the
    two order statistics with a partition instead of sorting every column: a
    sort of 8000 x 3137 draws took jax about 100 s on the CPU, the partition
    about 1 s.
    """
    n = samples.shape[0]
    # the position of the percentile among the n order statistics, computed in
    # the order XLA evaluates it (p * (n - 1) first, then / 100), which gives
    # the same weights as jax's
    positions = [
        np.float64(p) * np.float64(n - 1) / np.float64(100) for p in percents
    ]
    lows = [min(max(int(np.floor(q)), 0), n - 1) for q in positions]
    highs = [min(max(int(np.ceil(q)), 0), n - 1) for q in positions]
    ordered = np.partition(samples, sorted(set(lows) | set(highs)), axis=0)
    result = np.empty((len(percents), samples.shape[1]))
    for i, q in enumerate(positions):
        high_weight = q - np.floor(q)
        low_weight = np.float64(1) - high_weight
        low_values = ordered[lows[i]].tolist()
        high_values = ordered[highs[i]].tolist()
        result[i] = [
            math.fma(low, float(low_weight), high * float(high_weight))
            for low, high in zip(low_values, high_values)
        ]
    return result


def clamp_to_baseline(intervention, predictions, baseline, intervened):
    """
    The outbreak-size draws of an intervention that never exceed the
    baseline's in an intervened county; the counties the intervention does not
    touch are not clamped.

    In every draw the cases of an intervened county are the smaller of the
    intervention's and the baseline's: an intervention that raises the
    vaccination coverage of a county is not allowed to raise its outbreak
    size in a draw (the model has counties, mostly in states with a negative
    coefficient of the susceptible fraction, where it would). The counties the
    intervention does not touch keep the intervention's own draws, whatever
    they are against the baseline's (the draws of the two runs share the random
    key of scripts 07 and 11). `predictions` and `baseline` are
    (n_draws, n_counties) of the same counties; `intervened` is (n_counties,)
    booleans. Not for remove_bans, which lowers the coverage: the clamp would
    hide the cases it adds.
    """
    if intervention == "remove_bans":
        raise ValueError(
            "remove_bans lowers the coverage: its draws are not clamped to the baseline's"
        )
    return jnp.where(
        jnp.asarray(intervened)[None, :],
        jnp.minimum(predictions, baseline),
        predictions,
    )


def intervention_draws(
    intervention, baseline, intervention_pkg, proj_col_idx, clamp_draws=True
):
    """
    The outbreak-size draws of an intervention for the counties that it and
    the baseline both project, and which of those counties it intervenes.
    `baseline` is the baseline's draws of those counties, `intervention_pkg`
    what script 11 saved (predictions, fips, intervention_applied) and
    `proj_col_idx` the columns of its counties in the order of `baseline`.
    With `clamp_draws` the draws are clamped to the baseline's
    (`clamp_to_baseline`); without, they are as saved.
    """
    columns = np.asarray(proj_col_idx)
    predictions = intervention_pkg["predictions"][:, proj_col_idx]
    intervened = np.asarray(
        intervention_pkg["intervention_applied"], dtype=bool
    )[columns]
    if clamp_draws:
        predictions = clamp_to_baseline(
            intervention, predictions, baseline, intervened
        )
    return predictions, intervened


def draw_summary(samples, axis=None):
    """The mean, median and 2.5% and 97.5% percentiles of the draws (along
    `axis`, the whole array if None)."""
    mean = jnp.mean(samples, axis=axis)
    if (
        axis == 0
        and samples.ndim == 2
        and samples.dtype == np.float64
        and not np.isnan(np.asarray(samples)).any()
    ):
        # (n_draws, n_units) in double precision, the case of the county
        # tables: the percentiles by partition, not by jax's sort
        median, lower, upper = _quantiles_by_column(
            np.asarray(samples), [50.0, 2.5, 97.5]
        )
        return (
            mean,
            jnp.asarray(median),
            jnp.asarray(lower),
            jnp.asarray(upper),
        )
    return (
        mean,
        jnp.median(samples, axis=axis),
        jnp.percentile(samples, 2.5, axis=axis),
        jnp.percentile(samples, 97.5, axis=axis),
    )


def risk_ranks(cases, population):
    """The percentile (0 to 100, the highest being the highest risk) of
    each unit by its mean cases over the draws and by its mean incidence (its
    cases per person). `cases` is (n_draws, n_units) and `population` (n_units,)."""
    count_rank = risk_percentile(np.array(cases))
    incidence_rank = risk_percentile(
        np.array(cases / population.reshape(1, -1))
    )
    return count_rank, incidence_rank


def _scenario_samples(vac_scenario, year, all_future_samples, n_counties):
    raw = all_future_samples[(vac_scenario, year)]
    if raw.shape[1] != n_counties:
        raise ValueError(
            f"Shape mismatch for {vac_scenario} {year}: "
            f"expected {n_counties} counties, got {raw.shape[1]}"
        )
    return raw


def _float_column(values):
    """The values (a jax or numpy array) as the float64 column of a table."""
    return np.asarray(values, dtype=np.float64)


def _constant_column(value, n_rows):
    """A column of n_rows integers (the year of a block of rows)."""
    return pl.Series([value] * n_rows, dtype=pl.Int64)


# --- the vaccination scenarios (figure_validation_and_risk_projections) -------


def vaccination_scenario_effects(
    vaccination_scenarios,
    future_years,
    future_base_df,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    import_probability_samples,
    scenario_labels,
):
    """
    The risk percentiles of each county in each vaccination scenario and
    year: one row per county, year and scenario, with the county's
    probability of at least one international import (the same in every year,
    from `import_probability_samples`) and its expected cases with
    importations under the seeding of the year (outbreak_size.future_seeding)
    (each the mean, median and 95% interval over the draws) and its risk
    percentile by cases and by incidence.

    `future_base_df` has the counties (fips, state, county and pop) in the
    order of the columns of the draws, `all_future_samples` the outbreak
    draws by (scenario, year), `import_probability_samples` the probability
    of an international import of each county, (n_draws, n_counties), and
    `scenario_labels` the name each scenario has in the table.
    """
    fips_to_location = {}
    for row in future_base_df.select(
        ["fips", "state", "county", "pop"]
    ).iter_rows(named=True):
        fips_to_location[row["fips"]] = {
            "state": row["state"],
            "county": row["county"],
            "pop": row["pop"],
        }

    common_fips = future_base_df["fips"].to_list()
    common_pop = jnp.array(future_base_df["pop"].to_list())
    importation = importation_for_year(
        importation_samples, importation_count_samples
    )

    # the county columns, the same in every block
    locations = [fips_to_location[fips] for fips in common_fips]
    county_columns = {
        "state": [location["state"] for location in locations],
        "county": [location["county"] for location in locations],
        "fips": common_fips,
    }
    # the importation probability columns (the probability of an international
    # import of each county: its mean, median and 95% interval over the
    # draws), the same in every year, made once
    (
        importation_prob_mean,
        importation_prob_median,
        importation_prob_p025,
        importation_prob_p975,
    ) = draw_summary(import_probability_samples, axis=0)
    probability_columns = {
        "importation_probability_mean": _float_column(importation_prob_mean),
        "importation_probability_median": _float_column(
            importation_prob_median
        ),
        "importation_probability_p025": _float_column(importation_prob_p025),
        "importation_probability_p975": _float_column(importation_prob_p975),
    }

    # one block of rows (a frame, not a list of dicts) for each scenario and
    # year
    blocks = []

    # Loop through all scenarios
    for vac_scenario in vaccination_scenarios:
        print(f"Processing vaccination scenario: {vac_scenario}")

        for year in future_years:
            raw = _scenario_samples(
                vac_scenario, year, all_future_samples, len(common_fips)
            )
            imp, imp_count = importation(year)

            # Calculate cases for this year
            # Shape: (n_samples, n_counties)
            cases_county = cases_with_importations(raw, imp, imp_count)
            # the expected cases (with importations) and their 95% interval
            # over the draws, the cases the risk percentiles are made from
            (
                cases_mean,
                cases_median,
                cases_p025,
                cases_p975,
            ) = draw_summary(cases_county, axis=0)

            # --- SINGLE-YEAR risk percentiles ---
            count_rank, incidence_rank = risk_ranks(cases_county, common_pop)

            blocks.append(
                pl.DataFrame(
                    {
                        **county_columns,
                        "year": _constant_column(year, len(common_fips)),
                        "vaccination_scenario": [scenario_labels[vac_scenario]]
                        * len(common_fips),
                        **probability_columns,
                        "expected_cases_mean": _float_column(cases_mean),
                        "expected_cases_median": _float_column(cases_median),
                        "expected_cases_p025": _float_column(cases_p025),
                        "expected_cases_p975": _float_column(cases_p975),
                        "count_risk_percentile": _float_column(count_rank),
                        "incidence_risk_percentile": _float_column(
                            incidence_rank
                        ),
                    }
                )
            )

            # Free memory
            del cases_county, count_rank, incidence_rank

    # Sort for easier reading
    return pl.concat(blocks).sort(
        ["vaccination_scenario", "year", "state", "county"],
        maintain_order=True,
    )


def _state_columns(common_fips, fips_to_state):
    """The states of the counties (sorted) and, for each, the columns of the
    counties in it."""
    fips_states = [fips_to_state[f] for f in common_fips]
    unique_states = sorted(list(set(fips_states)))
    state_to_col_indices = {}
    for state in unique_states:
        state_to_col_indices[state] = jnp.array(
            [i for i, s in enumerate(fips_states) if s == state]
        )
    return unique_states, state_to_col_indices


def _float_summary(samples):
    mean, median, p025, p975 = draw_summary(samples)
    return {
        "mean": float(mean),
        "median": float(median),
        "p025": float(p025),
        "p975": float(p975),
    }


def state_vaccination_scenario_effects(
    vaccination_scenarios,
    future_years,
    future_base_df,
    all_future_samples,
    importation_samples,
    importation_count_samples,
    import_probability_samples,
    scenario_labels,
):
    """
    The risk percentiles of each state in each vaccination scenario and
    year: one row per state, year and scenario, with the state's probability
    of at least one international import and expected number of counties with
    an import (from `import_probability_samples`, the same in every year;
    mean, median and 95% interval over the draws) and its risk percentile
    by cases and by incidence (under the seeding of the year). The inputs are
    those of `vaccination_scenario_effects`.
    """
    fips_to_state = dict(zip(future_base_df["fips"], future_base_df["state"]))

    # Calculate state populations
    state_pop_df = future_base_df.group_by("state").agg(
        pl.col("pop").sum().alias("state_pop")
    )
    state_to_pop = dict(zip(state_pop_df["state"], state_pop_df["state_pop"]))

    common_fips = future_base_df["fips"].to_list()
    unique_states, state_to_col_indices = _state_columns(
        common_fips, fips_to_state
    )

    # State-level importation quantities from the county probabilities
    # Shape: (n_samples, n_counties) -> aggregate to (n_samples, n_states)
    # - the probability that the state has at least one import: one minus the
    #   probability that no county has one, for each posterior draw
    # - the expected number of counties with an import: the sum of the county
    #   probabilities (not a probability, it can exceed 1)
    importation = importation_for_year(
        importation_samples, importation_count_samples
    )
    # the same in every year: made once
    state_importation_stats = {}
    state_expected_counties_stats = {}
    for state in unique_states:
        county_probabilities = import_probability_samples[
            :, state_to_col_indices[state]
        ]
        state_importation_stats[state] = _float_summary(
            1 - jnp.prod(1 - county_probabilities, axis=1)
        )
        state_expected_counties_stats[state] = _float_summary(
            jnp.sum(county_probabilities, axis=1)
        )

    all_rows = []

    # Loop through all scenarios
    for vac_scenario in vaccination_scenarios:
        print(f"Processing state-level vaccination scenario: {vac_scenario}")

        for year in future_years:
            raw = _scenario_samples(
                vac_scenario, year, all_future_samples, len(common_fips)
            )

            imp, imp_count = importation(year)

            # Calculate cases for this year at county level
            # Shape: (n_samples, n_counties)
            cases_county = cases_with_importations(raw, imp, imp_count)

            # Aggregate to state level for this year
            cases_state_year = {}
            for state in unique_states:
                col_indices = state_to_col_indices[state]
                # Sum across counties in this state for each sample
                # Shape: (n_samples,)
                cases_state_year[state] = jnp.sum(
                    cases_county[:, col_indices], axis=1
                )

            del cases_county

            # --- SINGLE-YEAR risk percentiles at state level ---
            # Stack all states' samples for this year
            # Shape: (n_samples, n_states)
            cases_state_year_array = jnp.stack(
                [cases_state_year[state] for state in unique_states], axis=1
            )
            state_pops = jnp.array(
                [state_to_pop[state] for state in unique_states]
            )
            count_rank_states, incidence_rank_states = risk_ranks(
                cases_state_year_array, state_pops
            )

            # Create rows for each state
            for idx, state in enumerate(unique_states):
                all_rows.append(
                    {
                        "state": state,
                        "year": year,
                        "vaccination_scenario": scenario_labels[vac_scenario],
                        "importation_probability_mean": state_importation_stats[
                            state
                        ]["mean"],
                        "importation_probability_median": state_importation_stats[
                            state
                        ]["median"],
                        "importation_probability_p025": state_importation_stats[
                            state
                        ]["p025"],
                        "importation_probability_p975": state_importation_stats[
                            state
                        ]["p975"],
                        "expected_counties_with_import_mean": state_expected_counties_stats[
                            state
                        ]["mean"],
                        "expected_counties_with_import_median": state_expected_counties_stats[
                            state
                        ]["median"],
                        "expected_counties_with_import_p025": state_expected_counties_stats[
                            state
                        ]["p025"],
                        "expected_counties_with_import_p975": state_expected_counties_stats[
                            state
                        ]["p975"],
                        "count_risk_percentile": float(count_rank_states[idx]),
                        "incidence_risk_percentile": float(
                            incidence_rank_states[idx]
                        ),
                    }
                )

            # Free memory
            del cases_state_year, cases_state_year_array
            del count_rank_states, incidence_rank_states

    # Sort for easier reading
    return pl.DataFrame(all_rows).sort(
        ["vaccination_scenario", "year", "state"]
    )


# --- the interventions (figure_nonmedical_exemption_policy_interventions) -----


def _common_counties(first_fips_list, baseline_fips, fips_to_idx):
    """The counties that the baseline and the intervention both project (in
    the baseline's order) and their columns in each."""
    proj_fips_to_idx = {f: j for j, f in enumerate(first_fips_list)}
    common_fips = [f for f in baseline_fips if f in proj_fips_to_idx]
    baseline_col_idx = jnp.array([fips_to_idx[f] for f in common_fips])
    proj_col_idx = jnp.array([proj_fips_to_idx[f] for f in common_fips])
    return common_fips, baseline_col_idx, proj_col_idx


def county_intervention_effects(
    interventions,
    vaccination_scenarios,
    future_years,
    load_baseline,
    load_intervention,
    locations,
    importation_samples,
    importation_count_samples,
    baseline_fips,
    scenario_labels,
    intervention_labels,
    load_coverage_change,
    clamp_draws=True,
):
    """
    The percent change in outbreak size of each county under each
    intervention, in each vaccination scenario and year: one row per county,
    year, scenario and intervention, with the change in that year and the
    cumulative change since the first year (mean, median and 95% interval over
    the draws), its population, and the doses the intervention needs
    (outbreak_size.doses): the
    kindergarten cohort of the county, the increase in coverage that the
    intervention gives that year (percentage points, 0 where the intervention
    leaves the coverage below the scenario's baseline), the doses for the
    cohort of that year and their sum since the first year.

    The draws are loaded one year at a time: `load_baseline(scenario, year)`
    returns the baseline draws (one column per county of `baseline_fips`) and
    `load_intervention(intervention, scenario, year)` the intervention's
    {"fips": ..., "predictions": ...}, whose counties must be the same in
    every year. `locations` has the state, county, population and kindergarten
    cohort of each county (fips, state, county, pop and kindergarten_cohort).
    `load_coverage_change(intervention, scenario, year)` returns {fips: the
    coverage of the intervention minus the scenario's baseline coverage, in
    percentage points} for every county that the intervention projects.
    """
    fips_to_idx = {f: i for i, f in enumerate(baseline_fips)}
    importation = importation_for_year(
        importation_samples, importation_count_samples
    )

    fips_to_location = {}
    for row in locations.iter_rows(named=True):
        fips_to_location[row["fips"]] = {
            "state": row["state"],
            "county": row["county"],
            "pop": row["pop"],
            "kindergarten_cohort": row["kindergarten_cohort"],
        }

    # one block of rows (a frame, not a list of dicts) for each scenario,
    # intervention and year
    blocks = []

    # Loop through all combinations
    for vac_scenario in vaccination_scenarios:
        print(f"Processing vaccination scenario: {vac_scenario}")

        for intervention in interventions:
            print(f"  Processing intervention: {intervention}")

            # Track cumulative cases across years for each county
            cumulative_baseline_by_county = None
            cumulative_intervention_by_county = None

            # Get FIPS mapping from first year
            first_year = future_years[0]
            first_pkg = load_intervention(
                intervention, vac_scenario, first_year
            )
            first_fips_list = first_pkg["fips"]
            common_fips, baseline_col_idx, proj_col_idx = _common_counties(
                first_fips_list, baseline_fips, fips_to_idx
            )

            # the county columns of the rows of every year
            county_locations = [
                fips_to_location.get(
                    fips,
                    {
                        "state": "Unknown",
                        "county": "Unknown",
                        "pop": 0,
                        "kindergarten_cohort": 0,
                    },
                )
                for fips in common_fips
            ]
            county_columns = {
                "state": [location["state"] for location in county_locations],
                "county": [
                    location["county"] for location in county_locations
                ],
                "fips": common_fips,
                # the population of the county (the one that its risk
                # percentile per person uses; the same in every year)
                "population": [
                    int(round(location["pop"]))
                    for location in county_locations
                ],
                # the children of a kindergarten cohort (a fifth of those
                # aged 5-9)
                "kindergarten_cohort": _float_column(
                    [
                        location["kindergarten_cohort"]
                        for location in county_locations
                    ]
                ),
            }
            cohort = np.asarray(
                county_columns["kindergarten_cohort"], dtype=float
            )
            # the doses since the first year, for each county
            cumulative_doses = np.zeros(len(common_fips))

            del first_pkg  # Free memory

            for year in future_years:
                imp, imp_count = importation(year)
                baseline_samples = load_baseline(vac_scenario, year)
                intervention_pkg = load_intervention(
                    intervention, vac_scenario, year
                )
                require_same_fips(
                    intervention_pkg["fips"],
                    first_fips_list,
                    f"{intervention} {vac_scenario} {year}",
                )
                # the intervention's draws, clamped to the baseline's in the
                # intervened counties (`clamp_to_baseline`), and which counties
                # are intervened
                pred, intervened = intervention_draws(
                    intervention,
                    baseline_samples[:, baseline_col_idx],
                    intervention_pkg,
                    proj_col_idx,
                    clamp_draws,
                )

                # Calculate cases for this year
                # Baseline: (n_samples, n_common_counties)
                b_county = cases_with_importations(
                    baseline_samples[:, baseline_col_idx],
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )

                # Intervention: (n_samples, n_common_counties)
                i_county = cases_with_importations(
                    pred,
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )

                # Free memory
                del baseline_samples, intervention_pkg, pred

                # --- SINGLE-YEAR percent change (intervention vs baseline for this year only) ---
                # Shape: (n_samples, n_common_counties)
                pct_change_samples = percent_change(i_county, b_county)
                (
                    pct_change_mean,
                    pct_change_median,
                    pct_change_p025,
                    pct_change_p975,
                ) = draw_summary(pct_change_samples, axis=0)

                del pct_change_samples

                # --- CUMULATIVE percent change ---
                # Accumulate across years
                if cumulative_baseline_by_county is None:
                    cumulative_baseline_by_county = b_county
                    cumulative_intervention_by_county = i_county
                else:
                    cumulative_baseline_by_county = (
                        cumulative_baseline_by_county + b_county
                    )
                    cumulative_intervention_by_county = (
                        cumulative_intervention_by_county + i_county
                    )

                # Calculate cumulative percent change for EACH SAMPLE
                # Shape: (n_samples, n_common_counties)
                cumulative_pct_change_samples = percent_change(
                    cumulative_intervention_by_county,
                    cumulative_baseline_by_county,
                )
                (
                    cumulative_pct_change_mean,
                    cumulative_pct_change_median,
                    cumulative_pct_change_p025,
                    cumulative_pct_change_p975,
                ) = draw_summary(cumulative_pct_change_samples, axis=0)

                # --- the doses of this year's cohort ---
                # the coverage change of every county the intervention
                # projects must be there: a missing county is an error, not 0
                coverage_change = load_coverage_change(
                    intervention, vac_scenario, year
                )
                change = np.array(
                    [coverage_change[f] for f in common_fips], dtype=float
                )
                n_floored = int((change < 0).sum())
                print(
                    f"    {year}: the intervention leaves the coverage below "
                    f"the baseline's in {n_floored} of {len(change)} counties "
                    "(no doses there)"
                )
                # doses = 2 [doses per child] * cohort [children] *
                # max(change, 0) [points] / 100 [points per fraction]
                doses = additional_doses(cohort, change)
                cumulative_doses = cumulative_doses + doses

                # The rows of the counties of this year, as a frame
                blocks.append(
                    pl.DataFrame(
                        {
                            **county_columns,
                            "year": _constant_column(year, len(common_fips)),
                            "vaccination_scenario": [
                                scenario_labels[vac_scenario]
                            ]
                            * len(common_fips),
                            "intervention": [intervention_labels[intervention]]
                            * len(common_fips),
                            # whether the intervention changes this county
                            "intervened": intervened.tolist(),
                            "pct_change_mean": _float_column(pct_change_mean),
                            "pct_change_median": _float_column(
                                pct_change_median
                            ),
                            "pct_change_p025": _float_column(pct_change_p025),
                            "pct_change_p975": _float_column(pct_change_p975),
                            "cumulative_pct_change_mean": _float_column(
                                cumulative_pct_change_mean
                            ),
                            "cumulative_pct_change_median": _float_column(
                                cumulative_pct_change_median
                            ),
                            "cumulative_pct_change_p025": _float_column(
                                cumulative_pct_change_p025
                            ),
                            "cumulative_pct_change_p975": _float_column(
                                cumulative_pct_change_p975
                            ),
                            "coverage_increase_pp": _float_column(
                                np.maximum(change, 0.0)
                            ),
                            "additional_doses": _float_column(doses),
                            "cumulative_additional_doses": _float_column(
                                cumulative_doses
                            ),
                        }
                    )
                )

                # Free memory after processing this year
                del b_county, i_county, cumulative_pct_change_samples

            # Free cumulative arrays before moving to next intervention
            del (
                cumulative_baseline_by_county,
                cumulative_intervention_by_county,
            )

    # Sort for easier reading
    return pl.concat(blocks).sort(
        ["vaccination_scenario", "intervention", "year", "state", "county"],
        maintain_order=True,
    )


# --- the strategies, composed from the interventions that treat every county --
# Script 11 runs an intervention that treats EVERY county a strategy could
# treat (analysis/10_nme_policy_scenarios.py). A strategy that treats some of
# those counties, whole or in part, takes the draws of its counties from that
# run and the baseline's draws everywhere else; a county treated in the share s
# has the share s of its averted cases in every draw. The baseline is the run
# of script 11 without an intervention (the draws of the same code, posterior
# and random key as the interventions').


def composed_package(baseline, intervention_pkg, shares=None):
    """
    The draws of a strategy made of the counties of an intervention (what
    script 11 saved: predictions, fips, intervention_applied). `shares`
    (n_counties, from 0 to 1) is the share of each county that the strategy
    treats (the intervened counties whole if None). A treated county has
    share * intervention + (1 - share) * baseline in every draw (a share of a
    county is the same share of its averted cases, which may be negative, in
    every draw: nothing is clamped); every other
    county has the baseline's draws. `baseline` and the predictions are
    (n_draws, n_counties) of the same counties. Returns the package with these
    predictions and the treated counties as intervened.
    """
    baseline = np.asarray(baseline)
    predictions = np.asarray(intervention_pkg["predictions"])
    if shares is None:
        shares = np.asarray(
            intervention_pkg["intervention_applied"], dtype=float
        )
    shares = np.asarray(shares, dtype=float)
    composed = baseline + shares[None, :] * (predictions - baseline)
    return {
        **intervention_pkg,
        "predictions": jnp.asarray(composed),
        "intervention_applied": (shares > 0).tolist(),
    }


def averted_cases_by_year(
    load_baseline,
    load_intervention,
    scenario,
    intervention,
    future_years,
    importation,
    baseline_fips,
):
    """
    For each year, `(year, averted, baseline_cases)`, both (n_draws,
    n_counties) float32: the cases that treating a county WHOLE averts
    ((baseline - intervention) draws times the probability of an import,
    negative where the intervention has more cases; 0 in the counties the
    intervention does not change) and the
    baseline's cases with importations. `load_baseline(scenario, year)` is the
    draws of the run without an intervention and `load_intervention(
    intervention, scenario, year)` the package of the intervention (the
    counties of `baseline_fips`, in its order); `importation(year)` the
    importation draws (`importation_for_year`).
    """
    for year in future_years:
        probability, counts = importation(year)
        # float32 (counts of cases and probabilities are far inside its
        # precision) halves the memory of these (n_draws, n_counties) arrays
        baseline = np.asarray(load_baseline(scenario, year), dtype=np.float32)
        pkg = load_intervention(intervention, scenario, year)
        require_same_fips(
            pkg["fips"], baseline_fips, f"{intervention} {scenario} {year}"
        )
        treated = np.asarray(pkg["intervention_applied"], dtype=bool)
        probability = np.asarray(probability, dtype=np.float32)
        predictions = np.asarray(pkg["predictions"], dtype=np.float32)
        averted = np.where(
            treated[None, :],
            (baseline - predictions) * probability,
            np.float32(0.0),
        )
        baseline_cases = baseline * probability + np.asarray(
            counts, dtype=np.float32
        )
        del baseline, predictions, pkg
        yield year, averted, baseline_cases


def cumulative_averted(
    load_baseline,
    load_intervention,
    scenario,
    intervention,
    future_years,
    importation,
    baseline_fips,
):
    """
    The cases that treating each county whole averts, summed over the years
    (n_draws, n_counties, float32), and the baseline's cases of all the
    counties and years (n_draws,): the inputs of the curves of the cases
    averted along a ranked list of counties (`spend_curve`).
    """
    averted_total, baseline_total = None, None
    for _, averted, baseline_cases in averted_cases_by_year(
        load_baseline,
        load_intervention,
        scenario,
        intervention,
        future_years,
        importation,
        baseline_fips,
    ):
        year_total = baseline_cases.sum(axis=1, dtype=np.float64)
        if averted_total is None:
            averted_total, baseline_total = averted, year_total
        else:
            averted_total = averted_total + averted
            baseline_total = baseline_total + year_total
    return averted_total, baseline_total


def effects_of_units(averted, units):
    """The effect of treating each unit of a ranked list whole, (n_draws,
    n_units): `units` has the column indices of the counties of every unit (a
    county, or the counties of a state)."""
    return np.stack([averted[:, unit].sum(axis=1) for unit in units], axis=1)


def spend_curve(effects, costs, grid, whole_units):
    """
    The effect of treating the units of a ranked list, the first one first,
    as a function of the doses spent. `effects` (n_draws, n_units) is the
    effect of treating each unit whole and `costs` (n_units) its doses (a
    unit that costs nothing is left out); `grid` are the doses to evaluate.
    Returns (n_draws, len(grid)): the effect of the units paid for at each
    dose, plus, unless `whole_units`, the share of the next unit that the
    doses left pay for (a share of a unit has that share of its effect).
    NaN beyond the doses of the whole list.
    """
    costs = np.asarray(costs, dtype=float)
    keep = costs > 0
    effects = np.asarray(effects)[:, keep]
    costs = costs[keep]
    grid = np.asarray(grid, dtype=float)
    n = len(costs)
    paid_for = np.concatenate(
        [np.zeros((effects.shape[0], 1)), np.cumsum(effects, axis=1)], axis=1
    )
    spent = np.concatenate([[0.0], np.cumsum(costs)])
    whole = np.searchsorted(spent[1:], grid, side="right")  # units paid for
    curve = paid_for[:, whole]
    if not whole_units:
        nxt = np.minimum(whole, n - 1)
        share = np.where(
            whole < n, (grid - spent[np.minimum(whole, n)]) / costs[nxt], 0.0
        )
        curve = curve + effects[:, nxt] * share[None, :]
    curve[:, grid > spent[-1]] = np.nan
    return curve


def _add_summary(row, name, samples):
    """Add the median and the 95% interval of the draws (a 1-d array) to
    the row as name_median, name_p025 and name_p975."""
    p025, median, p975 = np.percentile(samples, [2.5, 50, 97.5])
    row[f"{name}_median"] = float(median)
    row[f"{name}_p025"] = float(p025)
    row[f"{name}_p975"] = float(p975)


def _treated_effect(averted, shares, one_hot):
    """The cases a strategy averts in the counties it treats, per draw: nationwide (n_draws)
    and by state (n_draws, n_states). `shares` is the share of each county (n_counties), the
    same in every draw, or (n_draws, n_counties) with the counties of each draw (the random
    strategy)."""
    shares = np.asarray(shares, dtype=np.float32)
    if shares.ndim == 1:
        return (
            (averted @ shares).astype(np.float64),
            (averted @ (shares[:, None] * one_hot)).astype(np.float64),
        )
    weighted = averted * shares
    return (
        weighted.sum(axis=1, dtype=np.float64),
        (weighted @ one_hot).astype(np.float64),
    )


def strategy_effects(
    strategies,
    scenario,
    future_years,
    load_baseline,
    load_intervention,
    load_coverage_change,
    importation,
    baseline_fips,
    locations,
    scenario_label,
):
    """
    The nationwide and state effects of strategies in a vaccination scenario,
    one pass over the draws of each intervention the strategies are made of.
    `strategies` is a list of dicts with `label`, `budget` (a label), `base`
    (the intervention, as in script 11) and `shares` (n_counties, the share of
    each county of `baseline_fips` that the strategy treats; or (n_draws,
    n_counties) for a strategy with counties of its own in each draw, whose
    doses and counties treated are the means over the draws). `locations` has
    fips, state and kindergarten_cohort of the counties;
    `load_coverage_change(intervention, scenario, year)` is {fips: the
    coverage of the intervention minus the scenario's baseline coverage
    (percentage points)}. Returns (nationwide rows, state rows), polars
    frames with one row per strategy and year (and state): the percent of the
    baseline's cases averted (median and 95% interval over the draws) in the
    year and since the first year, the cases averted, the doses of the
    strategy (2 doses per child added to the vaccinated, in the share treated,
    by year and since the first year), the counties it treats and, for the
    nationwide rows, the cases averted per 10,000 doses.
    """
    fips_to_state = dict(zip(locations["fips"], locations["state"]))
    states = [fips_to_state[f] for f in baseline_fips]
    state_names = sorted(set(states))
    one_hot = np.array(
        [[s == name for name in state_names] for s in states], dtype=np.float32
    )
    cohort_of = dict(zip(locations["fips"], locations["kindergarten_cohort"]))
    cohort = np.array([cohort_of[f] for f in baseline_fips], dtype=float)
    national_rows, state_rows = [], []
    for base in dict.fromkeys(s["base"] for s in strategies):
        mine = [s for s in strategies if s["base"] == base]
        total = {id(s): {} for s in mine}
        for year, averted, baseline_cases in averted_cases_by_year(
            load_baseline,
            load_intervention,
            scenario,
            base,
            future_years,
            importation,
            baseline_fips,
        ):
            change = load_coverage_change(base, scenario, year)
            cost = additional_doses(
                cohort, np.array([change[f] for f in baseline_fips])
            )
            nation_baseline = baseline_cases.sum(axis=1, dtype=np.float64)
            state_baseline = baseline_cases @ one_hot
            for s in mine:
                shares = np.asarray(s["shares"], dtype=np.float32)
                nation, state = _treated_effect(averted, shares, one_hot)
                # the doses: one number, or one per draw for counties of the draw's own
                doses_by_draw = (
                    (shares * cost).sum(axis=1)
                    if shares.ndim == 2
                    else float((shares * cost).sum())
                )
                doses = float(np.mean(doses_by_draw))
                run = total[id(s)]
                for key, value in (
                    ("nation", nation),
                    ("nation_baseline", nation_baseline),
                    ("state", state),
                    ("state_baseline", state_baseline.astype(np.float64)),
                    ("doses", doses_by_draw),
                ):
                    run[key] = run.get(key, 0) + value
                row = {
                    "vaccination_scenario": scenario_label,
                    "strategy": s["label"],
                    "budget": s["budget"],
                    "year": year,
                    "counties_treated": int(
                        round(float((shares > 0).sum(axis=-1).mean()))
                    ),
                    "doses": doses,
                    "cumulative_doses": float(np.mean(run["doses"])),
                }
                _add_summary(row, "cases_averted", nation)
                _add_summary(
                    row, "pct_averted", 100 * nation / nation_baseline
                )
                _add_summary(row, "cumulative_cases_averted", run["nation"])
                _add_summary(
                    row,
                    "cumulative_pct_averted",
                    100 * run["nation"] / run["nation_baseline"],
                )
                if np.all(run["doses"] > 0):
                    # [cases per draw] / [doses] * 10,000 [doses]
                    _add_summary(
                        row,
                        "cumulative_cases_averted_per_10k_doses",
                        1e4 * run["nation"] / run["doses"],
                    )
                national_rows.append(row)
                state_pct = (
                    100
                    * state
                    / np.where(state_baseline > 0, state_baseline, np.nan)
                )
                state_pct_total = (
                    100
                    * run["state"]
                    / np.where(
                        run["state_baseline"] > 0,
                        run["state_baseline"],
                        np.nan,
                    )
                )
                state_doses = (
                    ((shares * cost) @ one_hot).mean(axis=0)
                    if shares.ndim == 2
                    else ((shares * cost)[:, None] * one_hot).sum(axis=0)
                )
                for j, name in enumerate(state_names):
                    srow = {
                        "vaccination_scenario": scenario_label,
                        "strategy": s["label"],
                        "budget": s["budget"],
                        "year": year,
                        "state": name,
                        "doses": float(state_doses[j]),
                    }
                    _add_summary(srow, "pct_averted", state_pct[:, j])
                    _add_summary(
                        srow, "cumulative_pct_averted", state_pct_total[:, j]
                    )
                    state_rows.append(srow)
            del averted, baseline_cases
    return pl.DataFrame(national_rows), pl.DataFrame(state_rows)
