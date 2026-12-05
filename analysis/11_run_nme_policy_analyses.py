import gc
import os

os.environ["XLA_FLAGS"] = "--xla_gpu_enable_fast_min_max=false"
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"

import jax
import numpy as np

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")


import polars as pl
import yaml
from jax.random import PRNGKey, fold_in
from numpyro import enable_x64, set_host_device_count
from numpyro.infer import Predictive

enable_x64()
set_host_device_count(1)

from outbreak_size import adjacency
from outbreak_size.car_noncentered import (
    require_fit_units,
    use_saved_spatial_field,
)
from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    read_headline_models,
)
from outbreak_size.interventions import (
    BASELINE_ONLY_BASES,
    FEATURE_COLS,
    INTERVENTION_BASES,
    POLICY_SCENARIOS,
    base_file_name,
    build_projection_rows,
)
from outbreak_size.model_designs import (
    SET_COLUMNS,
    design_model,
    training_years,
)
from outbreak_size.model_inputs import (
    apply_covariate_scale,
    scale_covariates,
    stack_rows,
)
from outbreak_size.samples_io import load_samples, save_samples
from outbreak_size.validation import require_no_nulls

with open("params.yml", "r") as f:
    params = yaml.safe_load(f)

GLOBALS_PRIOR_SD = params["validation_globals_prior_sd"]
# the likelihood of the outcome and the scale of the vaccination covariates (see
# params.yml)
LIKELIHOOD = params["validation_likelihood"]
COVARIATE_SCALE = params["covariate_scale"]
MMR_EFFECTIVENESS = params.get("mmr_effectiveness")

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
output_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "outputs"
)

# the interventions of script 10 (every county a strategy could treat is
# treated; the strategies are composed from these runs afterwards); the
# baseline scenario comes first, so that the main figure can be built before
# the other scenarios are done
INTERVENTIONS = INTERVENTION_BASES
# a run can be limited to some interventions (exact names), so that the ones of
# the main figure can be run before the supplements':
# VAX_BASES="improve_all_5pp_resume,no_intervention" uv run analysis/11_...py
_bases = [x for x in os.environ.get("VAX_BASES", "").split(",") if x]
if _bases:
    _unknown = set(_bases) - set(INTERVENTION_BASES)
    if _unknown:
        raise ValueError(
            f"unknown interventions in VAX_BASES: {sorted(_unknown)}"
        )
    INTERVENTIONS = [x for x in INTERVENTION_BASES if x in _bases]

# the scenarios of the policy analyses (the baseline first)
VACCINATION_SCENARIOS = list(POLICY_SCENARIOS)

# a run can be limited to some scenarios, so that several processes share the
# work: VAX_SCENARIOS="no_change,baseline" uv run analysis/11_...py
_only = [x for x in os.environ.get("VAX_SCENARIOS", "").split(",") if x]
if _only:
    _unknown = set(_only) - set(VACCINATION_SCENARIOS)
    if _unknown:
        raise ValueError(
            f"unknown scenarios in VAX_SCENARIOS: {sorted(_unknown)}"
        )
    VACCINATION_SCENARIOS = [x for x in VACCINATION_SCENARIOS if x in _only]

FUTURE_YEARS = [2027, 2028, 2029, 2030]
# a run can also be limited to some years, in the order given, so that processes share the years of a scenario
# (a finished file is skipped, so give the later years to the extra process and let the main one go on from the earliest):
# VAX_SCENARIOS=universal_improvement VAX_YEARS=2030 uv run analysis/11_...py
_years = [int(x) for x in os.environ.get("VAX_YEARS", "").split(",") if x]
if _years:
    if not set(_years) <= set(FUTURE_YEARS):
        raise ValueError(f"unknown years in VAX_YEARS: {_years}")
    FUTURE_YEARS = _years


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # Step 1: the model script 07 fitted (the headline statistical model, from
    # the choice of 06b: if the choice changes, run 07 again), and the
    # training data (the same as the main run; the scaler of each combination
    # is fitted on it)
    # -------------------------------------------------------------------------
    design = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    ).statistical
    # script 07 trains on the cases through 2026
    years = training_years(design.start_year, 2027)
    print(f"Model of script 07: {design.name}")
    print(f"  trained on {years[0]}-{years[-1]}")
    print(
        f"  vaccination terms: {SET_COLUMNS[design.covariates][0]}, "
        f"{'spatial' if design.spatial else 'no spatial term'}, "
        f"{'pooled by state' if design.pooled else 'not pooled'}"
    )
    if not design.has_exemptions:
        print(
            "WARNING: this model has no exemption terms, so the changes of the "
            "exemption rates in the scenarios have no effect on its projections "
            "(the changes of the coverage still do)"
        )
    # the cases through 2026: the years script 07 trained on include 2026
    train = pl.read_csv(
        os.path.join(data_dir, "analysis_dataset_with_2026.csv"),
        schema_overrides={"fips": pl.String},
    ).filter(pl.col("year").is_in(years))
    assert sorted(train["year"].unique().to_list()) == years, (
        f"the training data have the years {sorted(train['year'].unique())}, "
        f"not the {years} of script 07's record"
    )

    print("Loaded training data.")

    # -------------------------------------------------------------------------
    # Step 2: Load posterior samples from main projection run (fit once, reuse)
    # -------------------------------------------------------------------------

    # posterior_samples must be saved from the main run. Load them:
    posterior_path = os.path.join(
        output_dir,
        f"posterior_samples_globals_prior_sd={GLOBALS_PRIOR_SD}.npz",
    )
    posterior_samples = load_samples(posterior_path)
    print(f"Loaded posterior samples: {list(posterior_samples.keys())}")
    # `mu` (the expected cases of the fitted rows) is a deterministic site of the
    # model: Predictive must recompute it for the new rows, not take the
    # fitted rows' values from the file
    posterior_samples = {
        k: v for k, v in posterior_samples.items() if k != "mu"
    }
    # the draws belong to the recorded design: the number of pooled vaccination
    # terms must agree
    n_iv = len(SET_COLUMNS[design.covariates][0])
    if posterior_samples["iv_global"].shape[-1] != n_iv:
        raise ValueError(
            f"the posterior samples have {posterior_samples['iv_global'].shape[-1]} pooled "
            f"terms but the recorded model ({design.name}) has {n_iv}: run script 07 again"
        )
    # the draws of a non-centred fit hold the white noise of the spatial field
    # and the field itself. The white noise is turned into a field with the
    # eigenvectors of the process that made the fit (their signs depend on the
    # BLAS threads), so a model built here would get another field: the white
    # noise is dropped and the model is built centred, on the field that was
    # fitted (car_noncentered.use_saved_spatial_field)
    posterior_samples = use_saved_spatial_field(posterior_samples)
    fitted_non_centered = "raw_spatial_effect_decentered" in posterior_samples

    # -------------------------------------------------------------------------
    # Step 3: Load intervention base datasets (the latest observed values,
    # held fixed)
    # -------------------------------------------------------------------------
    # the rows of an intervention are those of the scenario's own 2027 (see
    # interventions.base_file_name); a file shared by scenarios is read once
    intervention_bases = {}
    for intervention in INTERVENTIONS:
        for vax_scenario in VACCINATION_SCENARIOS:
            if (
                intervention in BASELINE_ONLY_BASES
                and vax_scenario != "baseline"
            ):
                continue
            file_name = base_file_name(intervention, vax_scenario)
            if file_name in intervention_bases:
                continue
            intervention_bases[file_name] = pl.read_csv(
                os.path.join(output_dir, file_name),
                schema_overrides={"fips": pl.String},
            )
            n_intervened = (
                intervention_bases[file_name]
                .filter(pl.col("intervention_applied"))
                .height
            )
            print(f"Loaded {file_name}: {n_intervened} intervened counties")

    # -------------------------------------------------------------------------
    # Step 4: Load adjacency data once
    # -------------------------------------------------------------------------
    adjacency_data = pl.read_csv(
        os.path.join(data_dir, "county_adjacencies.txt"),
        separator="|",
        schema_overrides={
            "County GEOID": pl.String,
            "Neighbor GEOID": pl.String,
        },
    )

    # -------------------------------------------------------------------------
    # Step 5: Run all combinations - OUTER LOOP: vaccination scenarios
    # -------------------------------------------------------------------------
    for vax_scenario in VACCINATION_SCENARIOS:
        print(f"\n{'=' * 80}")
        print(f"VACCINATION SCENARIO: {vax_scenario}")
        print(f"{'=' * 80}\n")

        for future_year in FUTURE_YEARS:
            print(f"\n{'-' * 80}")
            print(f"Year: {future_year}")
            print(f"{'-' * 80}\n")

            # Load the vaccination scenario projection for this year once
            vax_df = pl.read_csv(
                os.path.join(
                    output_dir,
                    f"projection_dataset_{vax_scenario}_{future_year}.csv",
                ),
                schema_overrides={"fips": pl.String},
            )

            for intervention in INTERVENTIONS:
                # a few interventions are run in the baseline scenario only
                if (
                    intervention in BASELINE_ONLY_BASES
                    and vax_scenario != "baseline"
                ):
                    continue
                out_path = os.path.join(
                    output_dir,
                    f"risk_projections_{intervention}_{vax_scenario}_{future_year}.npz",
                )
                # a file is written whole or not at all (save_samples), so one
                # that is there and newer than everything it is computed from
                # (the posterior draws of 07, the intervention base of 10, the
                # scenario rows of 05) is finished: a run that was cut off
                # continues where it stopped
                inputs = [
                    posterior_path,
                    os.path.join(
                        output_dir, base_file_name(intervention, vax_scenario)
                    ),
                    os.path.join(
                        output_dir,
                        f"projection_dataset_{vax_scenario}_{future_year}.csv",
                    ),
                ]
                # the expected cases (the mean `mu` of the outbreak size given the
                # draw: no sampling noise) of every run are saved next to the
                # draws, in files of their own (the expected-value version of
                # the analysis, about 100 MB a file)
                expected_path = os.path.join(
                    output_dir,
                    f"expected_projections_{intervention}_{vax_scenario}_{future_year}.npz",
                )
                want_expected = True
                newest_input = max(os.path.getmtime(f) for f in inputs)
                if (
                    os.path.exists(out_path)
                    and os.path.getmtime(out_path) > newest_input
                    and (
                        not want_expected
                        or (
                            os.path.exists(expected_path)
                            and os.path.getmtime(expected_path) > newest_input
                        )
                    )
                ):
                    print(f"  Skipping {intervention}: {out_path} is finished")
                    continue
                print(f"  Processing: {intervention}")

                intervention_base = intervention_bases[
                    base_file_name(intervention, vax_scenario)
                ]

                # Projection rows in the order of the scenario file (the
                # order 07 fitted the spatial effects in), with the
                # intervened counties edited in place
                proj_df = build_projection_rows(
                    vax_df, intervention_base, intervention
                ).with_columns(in_train=pl.lit(0))

                # Stack training data on top
                combined = stack_rows(
                    train.with_columns(in_train=pl.lit(1)), proj_df
                )

                # a null model input would silently give its county -1 cases
                require_no_nulls(
                    combined,
                    [*FEATURE_COLS, "pop", "state", "geoid"],
                    f"11 model inputs of {intervention} {vax_scenario} {future_year}",
                )

                # the vaccination covariates on the scale of the model, after the
                # intervention has edited the raw values
                combined = apply_covariate_scale(
                    combined, COVARIATE_SCALE, MMR_EFFECTIVENESS
                )

                # Scale features with the training rows
                scaled = scale_covariates(
                    combined, FEATURE_COLS, pl.col("in_train") == 1
                )

                # the saved spatial field is matched to the counties by position:
                # they must be those of the fit of 07 (the training rows, then
                # the rows of its baseline projection) in the same order
                require_fit_units(
                    combined["fips"].unique(maintain_order=True).to_list(),
                    pl.concat(
                        [
                            train.select("fips"),
                            pl.read_csv(
                                os.path.join(
                                    output_dir,
                                    "projection_dataset_baseline_2027.csv",
                                ),
                                schema_overrides={"fips": pl.String},
                            ).select("fips"),
                        ]
                    )["fips"]
                    .unique(maintain_order=True)
                    .to_list(),
                    f"11 {intervention} {vax_scenario} {future_year}",
                )

                # Assemble adjacency matrix for this county set
                adj_matrix = adjacency.assemble_adjacency_matrix(
                    adjacency_data,
                    combined["fips"].unique(maintain_order=True).to_list(),
                )

                # Build model with new covariates, reuse posterior
                model = design_model(
                    design,
                    combined,
                    scaled,
                    adj_matrix,
                    likelihood=LIKELIHOOD,
                    non_centered_car=fitted_non_centered,
                )

                # Predictive only — no MCMC refitting. The same key (of the
                # year) as the baseline projections of 07, on rows in the same
                # order, and a different key for each year
                predictive = Predictive(model.fit, posterior_samples)
                pred_samples = predictive(
                    fold_in(PRNGKey(params["seed"]), future_year),
                    is_observed=combined["in_train"].to_jax(),
                    cases=None,
                )

                predictions = pred_samples["cases"][
                    :, (combined["in_train"] == 0).to_jax()
                ]

                assert predictions.shape[1] == proj_df.height, (
                    f"Shape mismatch: {predictions.shape[1]} predictions but {proj_df.height} projection rows"
                )

                # Save predictions alongside county metadata so downstream
                # code always knows which counties were intervened
                save_samples(
                    out_path,
                    {
                        "predictions": predictions,
                        "fips": proj_df["fips"].to_list(),
                        "intervention_applied": proj_df[
                            "intervention_applied"
                        ].to_list(),
                        "state": proj_df["state"].to_list(),
                        "county": proj_df["county"].to_list(),
                    },
                )

                if want_expected:
                    # the mean outbreak size of the draw (capped at the
                    # population, as the model caps it), in float32 (about
                    # 100 MB a file: the cases are the integers of the draws)
                    save_samples(
                        expected_path,
                        {
                            "expected": np.asarray(
                                pred_samples["mu"][
                                    :, (combined["in_train"] == 0).to_jax()
                                ],
                                dtype=np.float32,
                            ),
                            "fips": proj_df["fips"].to_list(),
                            "intervention_applied": proj_df[
                                "intervention_applied"
                            ].to_list(),
                            "state": proj_df["state"].to_list(),
                            "county": proj_df["county"].to_list(),
                        },
                    )

                # JAX keeps every function it compiles, one per scenario here;
                # after about 110 of them the process runs out of memory
                # mappings ("LLVM compilation error: Cannot allocate
                # memory") although RAM is free, so free them after each file
                jax.clear_caches()
                gc.collect()

                print(
                    f"    Saved {out_path} — shape {predictions.shape}, "
                    f"{sum(proj_df['intervention_applied'].to_list())} intervened counties"
                )
