"""
Sensitivity of the intervention results to the model of the outbreaks (a mechanistic
intervention model beside the statistical one): the strategies of S4 at
every intensity (the benchmark of 8 cases) in the baseline vaccination scenario, with the cases they avert
over 2027-2030 under the headline statistical model (S4) and under the headline
mechanistic model.

The mechanistic model is the headline mechanistic model (headline_models.json): the
final outbreak size model of outbreak_size.mechanistic (vaccination coverage alone,
no state or year effects) fitted to the training window of the headline model (the
fit whose 2026 predictions are validated). Its
expected outbreak size in every county follows from the county's coverage
(theory_sizes -> predict_mean), so an intervention changes it through the coverage
the intervention gives the county (build_projection_rows: for the bans, the
coverage the ban brings; the exemptions themselves have no term in this model).
Everything else is the machinery of S4: the same strategies, ranked lists, shares
treated and doses (script 10), the same seeding of the imports of the future years
(outbreak_size.future_seeding) and the same composition of the averted cases
(outbreak_size.scenario_tables.strategy_effects), with the mechanistic mean in every
draw. The interval of the mechanistic model is therefore that of the imports only,
with no uncertainty of its parameters or of the number of cases of an outbreak.

Run after scripts 10 and 11 and figure_nonmedical_exemption_policy_interventions.py
(S4 is read for the statistical model). Writes
figures/table_supplemental_mechanistic_intervention_sensitivity.csv.

    uv run analysis/table_mechanistic_intervention_sensitivity.py
"""

import os

import numpy as np
import polars as pl
import yaml
from numpyro import enable_x64

enable_x64()

# the functions of the policy figure script that build the strategies of S4
import figure_nonmedical_exemption_policy_interventions as policy

from outbreak_size import scenario_tables
from outbreak_size.console import report_table
from outbreak_size.future_seeding import PROJECTION_YEARS, load_future_seeding
from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    read_headline_models,
)
from outbreak_size.interventions import (
    MAIN_RESIDENTS_GROUP,
    base_file_name,
    build_projection_rows,
)
from outbreak_size.mechanistic import (
    fit_mechanistic,
    predict_mean,
    theory_sizes,
)
from outbreak_size.model_designs import (
    start_year_of_model_name,
    training_years,
)
from outbreak_size.scenarios import VACCINATION_SCENARIO_LABELS

data_dir = "data"
output_dir = "outputs"
fig_dir = "figures"
S4_FILE = os.path.join(
    fig_dir,
    "supplemental_data_s4_nationwide_vaccine_scenarios_interventions_summary.csv",
)
OUTPUT_FILE = os.path.join(
    fig_dir, "table_supplemental_mechanistic_intervention_sensitivity.csv"
)
SCENARIO = "baseline"

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)


def percent_text(median, low, high):
    return f"{median:.1f} ({low:.1f}–{high:.1f})"


if __name__ == "__main__":
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    years = training_years(
        start_year_of_model_name(headline.mechanistic), 2026
    )
    # the model as 06 fits it for the validation of 2026 (analysis_dataset.csv,
    # every row of the training years; no state or year effects)
    train = pl.read_csv(
        os.path.join(data_dir, "analysis_dataset.csv"),
        schema_overrides={"fips": pl.String},
    ).filter(pl.col("year").is_in(years))
    lower, size = theory_sizes(
        train["estimated_mmr_cov"].to_numpy(),
        train["pop"].to_numpy(),
        params["mechanistic_r0"],
        params.get("mmr_effectiveness"),
    )
    fit = fit_mechanistic(lower, size, train["cases_outbreak"].to_numpy())
    print(
        f"Mechanistic model fitted to {years[0]}-{years[-1]} "
        f"({train.height} county-years): threshold size "
        f"{np.exp(fit['log_threshold']):.2f} cases, slope {fit['slope']:.3f}"
    )

    # the seeding of the imports; the places beyond the imports are placed by
    # the local risk of this model, its own baseline's expected outbreak size,
    # set below once the counties of the seeding are known
    seeding = load_future_seeding(
        output_dir, data_dir, params["future_seeding"], params["seed"], {}
    )
    baseline_fips = seeding.fips
    importation = scenario_tables.importation_for_year(seeding, None)
    inputs = policy.read_strategy_inputs(output_dir, baseline_fips)
    locations = policy._county_locations(output_dir)
    load_coverage_change = policy._coverage_change_loader(output_dir)

    projections, bases = {}, {}

    def rows_of(intervention, scenario, year):
        """The projection rows of an intervention (those script 11 gave the
        statistical model), in the order of the counties of the draws."""
        if (scenario, year) not in projections:
            projections[(scenario, year)] = pl.read_csv(
                os.path.join(
                    output_dir, f"projection_dataset_{scenario}_{year}.csv"
                ),
                schema_overrides={"fips": pl.String},
            )
        base_file = base_file_name(intervention, scenario)
        if base_file not in bases:
            bases[base_file] = pl.read_csv(
                os.path.join(output_dir, base_file),
                schema_overrides={"fips": pl.String},
            )
        rows = build_projection_rows(
            projections[(scenario, year)], bases[base_file], intervention
        )
        assert rows["fips"].to_list() == list(baseline_fips)
        return rows

    def mechanistic_draws(intervention, scenario, year):
        """(n_draws, n_counties): the mechanistic mean outbreak size of every
        county, the same in every draw, and the rows it came from."""
        rows = rows_of(intervention, scenario, year)
        lower, size = theory_sizes(
            rows["estimated_mmr_cov"].to_numpy(),
            rows["pop"].to_numpy(),
            params["mechanistic_r0"],
            params.get("mmr_effectiveness"),
        )
        mean = predict_mean(fit, lower, size).astype(np.float32)
        return np.tile(mean, (seeding.n_draws, 1)), rows

    def load_baseline(scenario, year):
        return mechanistic_draws("no_intervention", scenario, year)[0]

    seeding.risk_by_year = {
        year: load_baseline(SCENARIO, year)[0] for year in PROJECTION_YEARS
    }

    def load_intervention(intervention, scenario, year):
        draws, rows = mechanistic_draws(intervention, scenario, year)
        return {
            "predictions": draws,
            "fips": list(baseline_fips),
            "intervention_applied": rows["intervention_applied"].to_list(),
        }

    strategies = policy.strategy_list(inputs, [MAIN_RESIDENTS_GROUP])
    national, _ = scenario_tables.strategy_effects(
        strategies,
        SCENARIO,
        policy.FUTURE_YEARS,
        load_baseline,
        load_intervention,
        load_coverage_change,
        importation,
        baseline_fips,
        locations,
        VACCINATION_SCENARIO_LABELS[SCENARIO],
    )
    last = national.filter(pl.col("year") == policy.FUTURE_YEARS[-1])
    mechanistic = {
        (r["strategy"], r["budget"]): r for r in last.iter_rows(named=True)
    }
    statistical = {}
    if os.path.exists(S4_FILE):
        s4 = pl.read_csv(S4_FILE).filter(
            (
                pl.col("vaccination_scenario")
                == VACCINATION_SCENARIO_LABELS[SCENARIO]
            )
            & (pl.col("year") == policy.FUTURE_YEARS[-1])
        )
        statistical = {
            (r["strategy"], r["budget"]): r for r in s4.iter_rows(named=True)
        }
    else:
        print(f"{S4_FILE} is missing: the statistical columns are empty")
    rows = []
    for (strategy, budget), m in mechanistic.items():
        s = statistical.get((strategy, budget))
        rows.append(
            {
                "Strategy": strategy,
                "Budget": budget,
                "Counties treated": m["counties_treated"],
                "Statistical model: % of cases averted, 2027–2030": (
                    percent_text(
                        s["cumulative_pct_averted_median"],
                        s["cumulative_pct_averted_p025"],
                        s["cumulative_pct_averted_p975"],
                    )
                    if s
                    else ""
                ),
                "Mechanistic model: % of cases averted, 2027–2030": percent_text(
                    m["cumulative_pct_averted_median"],
                    m["cumulative_pct_averted_p025"],
                    m["cumulative_pct_averted_p975"],
                ),
            }
        )
    table = pl.from_dicts(rows)
    table.write_csv(OUTPUT_FILE)
    report_table(
        table,
        OUTPUT_FILE,
        "Cases averted by each intervention strategy under the statistical and the mechanistic outbreak model",
        "One row per strategy and budget in the baseline vaccination scenario (vaccination trends continue). The percentage of the "
        "projected cases of 2027-2030 that the strategy averts is shown under the headline statistical model (from the policy-analysis "
        "table S4) and under the headline mechanistic model, as the median (95% interval).",
        {
            "Mechanistic model: % of cases averted, 2027-2030": "median (95% interval) of the % of projected cases averted; "
            "the interval reflects the imports only, not the uncertainty of the model",
        },
    )
