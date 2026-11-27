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

import jax.numpy as jnp
import numpy as np
import polars as pl

from outbreak_size.doses import additional_doses
from outbreak_size.ranking import risk_percentile
from outbreak_size.validation import require_same_fips


def importation_for_year(importation_samples, importation_count_samples):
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


def percent_averted(intervention, baseline):
    """The percent of the baseline's cases that the intervention averts (0
    where the baseline has no cases): positive means cases averted."""
    return jnp.where(
        baseline > 0, ((baseline - intervention) / baseline) * 100, 0.0
    )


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
    they are against the baseline's (the two runs only differ there by the
    chance of the sampler). `predictions` and `baseline` are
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
    the draws), the county's risk percentiles under the intervention, its
    population, and the doses the intervention needs (outbreak_size.doses): the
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

            # Get population for common counties
            common_pop = jnp.array(
                [fips_to_location[f]["pop"] for f in common_fips]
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

                # --- SINGLE-YEAR risk percentiles ---
                intervention_count_rank, intervention_incidence_rank = (
                    risk_ranks(i_county, common_pop)
                )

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
                            "intervention_count_risk_percentile": _float_column(
                                intervention_count_rank
                            ),
                            "intervention_incidence_risk_percentile": _float_column(
                                intervention_incidence_rank
                            ),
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
                del intervention_count_rank, intervention_incidence_rank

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


def state_intervention_effects(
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
    The percent change in outbreak size of each state under each
    intervention, in each vaccination scenario and year: one row per state,
    year, scenario and intervention, as `county_intervention_effects` but
    for the sum of the state's counties (`locations` has fips, state, pop and
    kindergarten_cohort of each county). The inputs are those of
    `county_intervention_effects`. The doses of a state are the sum of the
    doses of its counties (each county's increase in coverage floored at 0
    before its doses are computed), in the counties the intervention projects;
    its kindergarten cohort is the sum of those counties' cohorts.
    """
    fips_to_idx = {f: i for i, f in enumerate(baseline_fips)}
    importation = importation_for_year(
        importation_samples, importation_count_samples
    )

    fips_to_state = dict(zip(locations["fips"], locations["state"]))
    fips_to_cohort = dict(
        zip(locations["fips"], locations["kindergarten_cohort"])
    )

    # Calculate state populations
    state_pop = locations.group_by("state").agg(
        pl.col("pop").sum().alias("state_pop")
    )
    state_to_pop = dict(zip(state_pop["state"], state_pop["state_pop"]))

    all_rows = []

    # Loop through all combinations
    for vac_scenario in vaccination_scenarios:
        print(f"Processing vaccination scenario: {vac_scenario}")

        for intervention in interventions:
            print(f"  Processing intervention: {intervention}")

            # Track cumulative cases by STATE across years
            cumulative_baseline_by_state = {}
            cumulative_intervention_by_state = {}

            # Get FIPS mapping from first year
            first_year = future_years[0]
            first_pkg = load_intervention(
                intervention, vac_scenario, first_year
            )
            first_fips_list = first_pkg["fips"]
            common_fips, baseline_col_idx, proj_col_idx = _common_counties(
                first_fips_list, baseline_fips, fips_to_idx
            )

            # Create mapping from common_fips to states
            fips_states = [
                fips_to_state.get(f, "Unknown") for f in common_fips
            ]
            unique_states = list(set(fips_states))

            # Pre-compute which column indices belong to which state
            state_to_col_indices = {}
            for state in unique_states:
                state_to_col_indices[state] = jnp.array(
                    [i for i, s in enumerate(fips_states) if s == state]
                )

            del first_pkg

            # the kindergarten cohort of each projected county, and the
            # doses since the first year of each state
            cohort = np.array(
                [fips_to_cohort[f] for f in common_fips], dtype=float
            )
            state_cohort = {
                state: float(
                    cohort[np.asarray(state_to_col_indices[state])].sum()
                )
                for state in unique_states
            }
            cumulative_doses_by_state = {state: 0.0 for state in unique_states}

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
                # intervened counties (`clamp_to_baseline`)
                pred, _ = intervention_draws(
                    intervention,
                    baseline_samples[:, baseline_col_idx],
                    intervention_pkg,
                    proj_col_idx,
                    clamp_draws,
                )

                # the doses of the cohort of this year in each county (as in
                # county_intervention_effects: a county missing from the
                # coverage changes is an error), summed to the states
                coverage_change = load_coverage_change(
                    intervention, vac_scenario, year
                )
                change = np.array(
                    [coverage_change[f] for f in common_fips], dtype=float
                )
                county_doses = additional_doses(cohort, change)
                doses_by_state = {
                    state: float(
                        county_doses[
                            np.asarray(state_to_col_indices[state])
                        ].sum()
                    )
                    for state in unique_states
                }
                for state in unique_states:
                    cumulative_doses_by_state[state] += doses_by_state[state]

                # Calculate cases for this year (county level)
                # Shape: (n_samples, n_common_counties)
                b_county = cases_with_importations(
                    baseline_samples[:, baseline_col_idx],
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )
                i_county = cases_with_importations(
                    pred,
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )

                # Free county-level data immediately
                del baseline_samples, intervention_pkg, pred

                # Aggregate to state level for this year
                b_state_year = {}
                i_state_year = {}

                for state in unique_states:
                    col_indices = state_to_col_indices[state]
                    # Sum across counties in this state for each sample
                    # Shape: (n_samples,)
                    b_state_year[state] = jnp.sum(
                        b_county[:, col_indices], axis=1
                    )
                    i_state_year[state] = jnp.sum(
                        i_county[:, col_indices], axis=1
                    )

                # Free county arrays
                del b_county, i_county

                # --- SINGLE-YEAR risk percentiles at state level ---
                # Stack all states' samples for this year
                # Shape: (n_samples, n_states)
                i_state_year_array = jnp.stack(
                    [i_state_year[state] for state in unique_states], axis=1
                )
                state_pops = jnp.array(
                    [state_to_pop[state] for state in unique_states]
                )
                (
                    intervention_count_rank_states,
                    intervention_incidence_rank_states,
                ) = risk_ranks(i_state_year_array, state_pops)

                # Accumulate across years at state level
                if not cumulative_baseline_by_state:
                    cumulative_baseline_by_state = b_state_year
                    cumulative_intervention_by_state = i_state_year
                else:
                    for state in unique_states:
                        cumulative_baseline_by_state[state] = (
                            cumulative_baseline_by_state[state]
                            + b_state_year[state]
                        )
                        cumulative_intervention_by_state[state] = (
                            cumulative_intervention_by_state[state]
                            + i_state_year[state]
                        )

                # Calculate percent changes at STATE level for each sample
                for idx, state in enumerate(unique_states):
                    # --- SINGLE-YEAR percent change (intervention vs baseline for this year only) ---
                    # Shape: (n_samples,)
                    pct_change = _float_summary(
                        percent_change(
                            i_state_year[state], b_state_year[state]
                        )
                    )

                    # --- CUMULATIVE percent change ---
                    # Shape: (n_samples,)
                    cumulative_pct_change = _float_summary(
                        percent_change(
                            cumulative_intervention_by_state[state],
                            cumulative_baseline_by_state[state],
                        )
                    )

                    all_rows.append(
                        {
                            "state": state,
                            "year": year,
                            "vaccination_scenario": scenario_labels[
                                vac_scenario
                            ],
                            "intervention": intervention_labels[intervention],
                            "intervention_count_risk_percentile": float(
                                intervention_count_rank_states[idx]
                            ),
                            "intervention_incidence_risk_percentile": float(
                                intervention_incidence_rank_states[idx]
                            ),
                            "pct_change_mean": pct_change["mean"],
                            "pct_change_median": pct_change["median"],
                            "pct_change_p025": pct_change["p025"],
                            "pct_change_p975": pct_change["p975"],
                            "cumulative_pct_change_mean": cumulative_pct_change[
                                "mean"
                            ],
                            "cumulative_pct_change_median": cumulative_pct_change[
                                "median"
                            ],
                            "cumulative_pct_change_p025": cumulative_pct_change[
                                "p025"
                            ],
                            "cumulative_pct_change_p975": cumulative_pct_change[
                                "p975"
                            ],
                            "kindergarten_cohort": state_cohort[state],
                            "additional_doses": doses_by_state[state],
                            "cumulative_additional_doses": cumulative_doses_by_state[
                                state
                            ],
                        }
                    )

                # Free year-level state data
                del b_state_year, i_state_year
                del i_state_year_array
                del (
                    intervention_count_rank_states,
                    intervention_incidence_rank_states,
                )

            # Free cumulative state arrays before moving to next intervention
            del cumulative_baseline_by_state, cumulative_intervention_by_state

    # Sort for easier reading
    return pl.DataFrame(all_rows).sort(
        ["vaccination_scenario", "intervention", "year", "state"]
    )


AVERTED_GROUPS = (
    "single_year_pct_averted",
    "cumulative_pct_averted",
    "single_year_pct_averted_touched",
    "cumulative_pct_averted_touched",
)


def _nationwide_row(
    scenario_label, intervention_label, year, single, total, averted=None
):
    row = {
        "vaccination_scenario": scenario_label,
        "intervention": intervention_label,
        "year": year,
        "single_year_cases_mean": single["mean"],
        "single_year_cases_median": single["median"],
        "single_year_cases_p025": single["p025"],
        "single_year_cases_p975": single["p975"],
        "cumulative_cases_mean": total["mean"],
        "cumulative_cases_median": total["median"],
        "cumulative_cases_p025": total["p025"],
        "cumulative_cases_p975": total["p975"],
    }
    # the percent of the baseline's cases that the intervention averts, in
    # every county and in the counties it intervenes ("touched"), in the year
    # and since the first year: empty for a baseline row
    for group in AVERTED_GROUPS:
        for statistic in ("median", "p025", "p975"):
            row[f"{group}_{statistic}"] = (
                None if averted is None else averted[group][statistic]
            )
    return row


def nationwide_summary(
    interventions,
    vaccination_scenarios,
    future_years,
    load_baseline,
    load_intervention,
    importation_samples,
    importation_count_samples,
    baseline_fips,
    scenario_labels,
    intervention_labels,
    clamp_draws=True,
):
    """
    The nationwide cases (the sum of all counties) with every vaccination
    scenario and intervention: one row per scenario, intervention ("baseline"
    for none) and year, with the mean, median and 95% interval over the draws
    of the cases in that year and cumulative since the first year. The rows of
    the interventions also have the percent of the baseline's cases that the
    intervention averts (positive: averted; the median and 95% interval over the
    draws), in the year and since the first year, for all the counties and for
    the counties the intervention changes only ("touched"). All the cases
    include the importations. The inputs are those of
    `county_intervention_effects`.
    """
    fips_to_idx = {f: i for i, f in enumerate(baseline_fips)}
    importation = importation_for_year(
        importation_samples, importation_count_samples
    )

    all_rows = []

    # First, process baseline scenarios (no intervention)
    for vac_scenario in vaccination_scenarios:
        print(f"Processing baseline for vaccination scenario: {vac_scenario}")

        cumulative_baseline_nationwide = None

        for year in future_years:
            imp, imp_count = importation(year)
            baseline_samples = load_baseline(vac_scenario, year)

            # Calculate cases for this year across all counties
            # Shape: (n_samples, n_counties)
            b_nationwide = cases_with_importations(
                baseline_samples, imp, imp_count
            )

            # Sum across all counties for each sample
            # Shape: (n_samples,)
            b_nationwide_total = jnp.sum(b_nationwide, axis=1)

            del baseline_samples, b_nationwide

            # Calculate single-year summary statistics
            single_year = _float_summary(b_nationwide_total)

            # Accumulate across years
            if cumulative_baseline_nationwide is None:
                cumulative_baseline_nationwide = b_nationwide_total
            else:
                cumulative_baseline_nationwide = (
                    cumulative_baseline_nationwide + b_nationwide_total
                )

            # Append the results for this year
            all_rows.append(
                _nationwide_row(
                    scenario_labels[vac_scenario],
                    "baseline",
                    year,
                    single_year,
                    _float_summary(cumulative_baseline_nationwide),
                )
            )

            del b_nationwide_total

        del cumulative_baseline_nationwide

    # Now process interventions
    for vac_scenario in vaccination_scenarios:
        print(
            f"Processing interventions for vaccination scenario: {vac_scenario}"
        )

        for intervention in interventions:
            print(f"  Processing intervention: {intervention}")

            cumulative_intervention_nationwide = None
            # the baseline's cases in the counties both runs project, and the
            # cases of both runs in the intervened counties, since the first year
            cumulative_baseline_common = None
            cumulative_baseline_touched = None
            cumulative_intervention_touched = None

            # Get FIPS mapping from first year
            first_year = future_years[0]
            first_pkg = load_intervention(
                intervention, vac_scenario, first_year
            )
            first_fips_list = first_pkg["fips"]
            common_fips, baseline_col_idx, proj_col_idx = _common_counties(
                first_fips_list, baseline_fips, fips_to_idx
            )
            del first_pkg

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
                pred, intervened = intervention_draws(
                    intervention,
                    baseline_samples[:, baseline_col_idx],
                    intervention_pkg,
                    proj_col_idx,
                    clamp_draws,
                )
                touched = jnp.array(np.flatnonzero(intervened))

                # Calculate the cases of both runs in the common counties
                b_county = cases_with_importations(
                    baseline_samples[:, baseline_col_idx],
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )
                i_county = cases_with_importations(
                    pred,
                    imp[:, baseline_col_idx],
                    imp_count[:, baseline_col_idx],
                )

                del baseline_samples, intervention_pkg, pred

                # Sum across all counties (and across the intervened ones)
                # for each sample. Shape: (n_samples,)
                i_nationwide_total = jnp.sum(i_county, axis=1)
                b_common_total = jnp.sum(b_county, axis=1)
                i_touched_total = jnp.sum(i_county[:, touched], axis=1)
                b_touched_total = jnp.sum(b_county[:, touched], axis=1)

                del i_county, b_county

                # Calculate single-year summary statistics
                single_year = _float_summary(i_nationwide_total)

                # Accumulate across years
                if cumulative_intervention_nationwide is None:
                    cumulative_intervention_nationwide = i_nationwide_total
                    cumulative_baseline_common = b_common_total
                    cumulative_intervention_touched = i_touched_total
                    cumulative_baseline_touched = b_touched_total
                else:
                    cumulative_intervention_nationwide = (
                        cumulative_intervention_nationwide + i_nationwide_total
                    )
                    cumulative_baseline_common = (
                        cumulative_baseline_common + b_common_total
                    )
                    cumulative_intervention_touched = (
                        cumulative_intervention_touched + i_touched_total
                    )
                    cumulative_baseline_touched = (
                        cumulative_baseline_touched + b_touched_total
                    )

                averted = {
                    "single_year_pct_averted": _float_summary(
                        percent_averted(i_nationwide_total, b_common_total)
                    ),
                    "cumulative_pct_averted": _float_summary(
                        percent_averted(
                            cumulative_intervention_nationwide,
                            cumulative_baseline_common,
                        )
                    ),
                    "single_year_pct_averted_touched": _float_summary(
                        percent_averted(i_touched_total, b_touched_total)
                    ),
                    "cumulative_pct_averted_touched": _float_summary(
                        percent_averted(
                            cumulative_intervention_touched,
                            cumulative_baseline_touched,
                        )
                    ),
                }

                # Append the results for this year
                all_rows.append(
                    _nationwide_row(
                        scenario_labels[vac_scenario],
                        intervention_labels[intervention],
                        year,
                        single_year,
                        _float_summary(cumulative_intervention_nationwide),
                        averted,
                    )
                )

                del i_nationwide_total, b_common_total
                del i_touched_total, b_touched_total

            del cumulative_intervention_nationwide, cumulative_baseline_common
            del cumulative_intervention_touched, cumulative_baseline_touched

    # Sort for easier reading
    return pl.DataFrame(all_rows, infer_schema_length=None).sort(
        ["vaccination_scenario", "intervention", "year"]
    )
