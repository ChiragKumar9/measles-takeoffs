"""
Extended Data figure: the cases of 2026 in all places together, observed so far
(the national count) against the cases the headline statistical model and the
mechanistic model predict for the year (draws seeded with the places with cases
per import and the imports of 2025 and their spread: outbreak_size.future_seeding).
This is the panel b of the earlier version of the validation figure
(figure_validation_and_risk_projections.py draws it with the same function).

Reads what that script reads for its 2026 panels (the headline models, their 2026
validation draws, the importation draws, the case data of 2026) and writes
figures/figure_supplemental_2026_nationwide_cases.png and .pdf.
"""

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# the drawing function, the paths and the style of the validation figure
from figure_validation_and_risk_projections import (
    GLOBALS_PRIOR_SD,
    LATER_YEAR,
    NATIONAL_CASES_2026,
    data_dir,
    fig_dir,
    output_dir,
    params,
    plot_violin,
    tight_log_limits,
)

from outbreak_size.flag_discordance import COVARIATES
from outbreak_size.future_seeding import (
    make_future_seeding,
    seeded_total_draws,
)
from outbreak_size.headline_models import (
    HEADLINE_FILE_NAME,
    read_headline_models,
)
from outbreak_size.model_colors import MECHANISTIC_COLOR, STATISTICAL_COLOR
from outbreak_size.model_designs import training_years
from outbreak_size.samples_io import load_samples
from outbreak_size.validation import keep_rows, validation_file_name
from outbreak_size.year_rows import observed_county_years, validation_year_rows


def plot_totals(ax, observed, statistical, mechanistic):
    """The draws of the two models (violins with the median and the interquartile
    range) on a log axis, with the observed national count, a star on each
    violin, and a legend for the star."""
    plot_violin(ax, statistical, 0, STATISTICAL_COLOR, 0.6)
    plot_violin(ax, mechanistic, 1, MECHANISTIC_COLOR, 0.6)
    star = ax.scatter(
        [0, 1],
        [observed, observed],
        color="k",
        marker="*",
        s=400,
        zorder=10,
        label="Observed (December)",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Statistical", "Mechanistic"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("2026 nationwide cases (N)")
    low = min(
        observed,
        np.percentile(statistical, 2.5),
        np.percentile(mechanistic, 2.5),
    )
    high = max(
        observed,
        np.percentile(statistical, 97.5),
        np.percentile(mechanistic, 97.5),
    )
    ax.set_yscale("log")
    bottom, top = tight_log_limits(max(low, 1), high)
    ax.set_ylim(bottom, top)
    ticks = [
        10**k
        for k in range(
            int(np.ceil(np.log10(bottom))), int(np.floor(np.log10(top))) + 1
        )
    ]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:,}" for t in ticks])
    # above the axes, so that a violin cannot run behind it
    ax.legend(
        handles=[star],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        edgecolor="black",
        fontsize=24,
    )


if __name__ == "__main__":
    headline = read_headline_models(
        os.path.join(output_dir, HEADLINE_FILE_NAME)
    )
    design = headline.statistical
    fold_file = os.path.join(
        output_dir,
        validation_file_name(
            training_years(design.start_year, LATER_YEAR),
            design.pooled,
            design.spatial,
            design.covariates,
            GLOBALS_PRIOR_SD,
        ),
    )
    mechanistic_fold_file = os.path.join(
        output_dir,
        "predictive_final_outbreak_size_predictions_"
        f"{training_years(headline.mechanistic_start_year, LATER_YEAR)}.npz",
    )
    with_2026 = "00_explore_data.py and 01_assemble_analysis_dataset.py"
    inputs = {
        fold_file: "06_rolling_validation.py --headline-2026",
        mechanistic_fold_file: "06_rolling_validation.py --headline-2026",
        os.path.join(data_dir, "analysis_dataset_with_2026.csv"): with_2026,
        os.path.join(data_dir, "missing_counties_with_2026.csv"): with_2026,
    }
    absent = {p: by for p, by in inputs.items() if not os.path.exists(p)}
    if absent:
        raise FileNotFoundError(
            "the figure needs files that are not there yet:\n"
            + "\n".join(f"  {p} (made by {by})" for p, by in absent.items())
        )

    # the importation draws of the places (as in the validation figure)
    import_df = pl.read_csv(
        os.path.join(output_dir, "empirical_importation_probability.csv"),
        schema_overrides={"fips": pl.String},
    )
    with open(
        os.path.join(
            output_dir, "empirical_importation_probability_samples.pkl"
        ),
        "rb",
    ) as f:
        probability_samples = pickle.load(f)
    with open(
        os.path.join(output_dir, "empirical_importation_count_samples.pkl"),
        "rb",
    ) as f:
        count_samples = pickle.load(f)
    import_df = import_df.with_columns(
        importation_probability_samples=pl.Series(probability_samples),
        expected_importations_samples=pl.Series(count_samples),
    )

    # the places of 2026 and the outbreak size draws of both models for them
    analysis_2026 = observed_county_years(
        pl.read_csv(
            os.path.join(data_dir, "analysis_dataset_with_2026.csv"),
            schema_overrides={"fips": pl.String},
        ),
        pl.read_csv(
            os.path.join(data_dir, "missing_counties_with_2026.csv"),
            schema_overrides={"fips": pl.String},
        ),
    )
    places_2026, keep_2026 = validation_year_rows(
        LATER_YEAR, output_dir, import_df, analysis_2026, list(COVARIATES)
    )
    size_statistical = np.asarray(
        keep_rows(load_samples(fold_file), keep_2026, "2026 fold draws"),
        dtype=np.float64,
    )
    size_mechanistic = np.asarray(
        keep_rows(
            load_samples(mechanistic_fold_file)["cases"],
            keep_2026,
            "2026 mechanistic draws",
        ),
        dtype=np.float64,
    )
    expected_imports = np.vstack(
        list(places_2026["expected_importations_samples"].to_numpy())
    ).T
    import_probability = np.vstack(
        list(places_2026["importation_probability_samples"].to_numpy())
    ).T
    assert (
        size_statistical.shape
        == size_mechanistic.shape
        == expected_imports.shape
    ), "the draws of the 2026 places do not line up"

    # the seeding of 2026 and the totals, as in the validation figure (the same
    # seeds, so the draws are the same)
    seeding_2026 = make_future_seeding(
        import_probability,
        expected_imports,
        data_dir,
        params["future_seeding"],
        params["seed"],
    )
    totals = {}
    for name, size in (
        ("Statistical", size_statistical),
        ("Mechanistic", size_mechanistic),
    ):
        probability_2026, imports_2026 = seeding_2026(
            LATER_YEAR, risk=size.mean(axis=0)
        )
        rng = np.random.default_rng([params["seed"], LATER_YEAR, 3])
        totals[name] = seeded_total_draws(
            size, probability_2026, imports_2026, rng
        )
        lower, median, upper = np.percentile(totals[name], [2.5, 50, 97.5])
        print(
            f"{LATER_YEAR} cases, {name}: median {median:,.0f}, mean {totals[name].mean():,.0f}, "
            f"95% interval [{lower:,.0f}, {upper:,.0f}]; observed (national) "
            f"{NATIONAL_CASES_2026:,} "
            f"({100 * (totals[name] <= NATIONAL_CASES_2026).mean():.1f}th percentile)"
        )

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plot_totals(
        ax, NATIONAL_CASES_2026, totals["Statistical"], totals["Mechanistic"]
    )
    fig.tight_layout()
    path = os.path.join(fig_dir, "figure_supplemental_2026_nationwide_cases")
    fig.savefig(f"{path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{path}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}.png and {path}.pdf")
