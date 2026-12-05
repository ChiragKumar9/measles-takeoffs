"""
Do the 2025 measles counties with school-level vaccination data differ from
those without? (R3 Comment 12, appendix table.)

Unit: county-years of 2025 with measles (cases > 0) in data/analysis_dataset.csv,
real counties only (5-digit FIPS; the multi-county reporting units cannot be
matched to school data). Groups: 'with' = the county has at least one row in
data/school_vaccination_counties.csv for school year 2024-25 (year_end 2025),
copied school years left out; 'without' = the rest.

Columns: mean (median) per group, standardized mean difference (SMD, pooled SD),
the naive Mann-Whitney p (counties treated as independent), and a permutation p
in which whole states are resampled: school data are published by state, so the
group label is the same for every county of a state, and the labels are shuffled
among states (same number of 'with' states), keeping each state's counties
together. Statistic: the tie-corrected Mann-Whitney |z| (U standardized by its
null mean and SD, since the number of counties per group changes from one
permutation to the next). p = (1 + #{|z_perm| >= |z_obs|}) / (1 + P), two-sided.

Run from the repo root:
    uv run analysis/table_school_data_balance_permutation.py
Writes scratchpad/permutation_28/school_data_balance_permutation.csv
"""

import os

import numpy as np
import polars as pl
from scipy import stats

root = os.path.dirname(os.path.dirname(__file__))
output_dir = os.path.join(root, "scratchpad", "permutation_28")
SEED = 20261203
N_PERM = 10_000

VARIABLES = [
    ("MMR coverage (%)", "estimated_mmr_cov"),
    ("Nonmedical exemptions (%)", "nonmed_exempt_pct"),
    ("Medical exemptions (%)", "med_exempt_pct"),
    ("Population", "pop"),
    ("Population density (per sq km)", "pop_density"),
    ("Median household income ($)", "median_household_income"),
    ("Fraction white", "fraction_white"),
    ("Fraction under 5", "fraction_under_5"),
    ("Fraction school-aged", "fraction_school_aged"),
    ("Fraction in public school", "fraction_public"),
    ("Fraction with a graduate degree", "fraction_graduate_degree"),
    ("Average household size", "avg_house_size"),
    ("Measles cases in 2025", "cases"),
    ("Outbreak cases in 2025", "cases_outbreak"),
]


def state_permutation_mwu(values, group, state, n_perm=N_PERM, seed=SEED):
    """Mann-Whitney U of values[group] vs values[~group] with a permutation p
    that shuffles the group label among whole states.

    Returns (U, z_obs, p_perm, z_null): U of the True group, its tie-corrected
    z, the two-sided permutation p and the n_perm null z values.
    """
    values, group, state = (
        np.asarray(values, float),
        np.asarray(group, bool),
        np.asarray(state),
    )
    states, idx = np.unique(state, return_inverse=True)
    label = np.zeros(len(states), bool)
    label[idx[group]] = True
    assert np.array_equal(label[idx], group), (
        "group label varies within a state"
    )

    ranks = stats.rankdata(values)  # pooled ranks: fixed under any relabelling
    N = len(values)
    _, t = np.unique(values, return_counts=True)
    tie = (t**3 - t).sum() / (N * (N - 1))
    rank_sum = np.bincount(
        idx, weights=ranks, minlength=len(states)
    )  # per state
    count = np.bincount(idx, minlength=len(states)).astype(float)

    def z_of(lab):  # lab: (..., n_states) boolean; returns (U, z)
        n1 = lab @ count
        n2 = N - n1
        u = lab @ rank_sum - n1 * (n1 + 1) / 2
        return u, (u - n1 * n2 / 2) / np.sqrt(n1 * n2 / 12 * ((N + 1) - tie))

    u_obs, z_obs = z_of(label.astype(float))
    rng = np.random.default_rng(seed)
    perms = rng.permuted(np.tile(label, (n_perm, 1)), axis=1).astype(float)
    _, z_null = z_of(perms)
    p = (1 + np.sum(np.abs(z_null) >= np.abs(z_obs) - 1e-12)) / (1 + n_perm)
    return u_obs, z_obs, p, z_null


if __name__ == "__main__":
    df = pl.read_csv(
        os.path.join(root, "data", "analysis_dataset.csv"),
        schema_overrides={"fips": pl.String},
    )
    sch = pl.read_csv(
        os.path.join(root, "data", "school_vaccination_counties.csv"),
        schema_overrides={"county_fips": pl.String},
        columns=["county_fips", "year_end", "copied_year"],
    ).filter(
        (pl.col("year_end") == 2025) & ~pl.col("copied_year").fill_null(False)
    )
    has = (
        sch.select(fips="county_fips")
        .unique()
        .with_columns(has_school=pl.lit(True))
    )
    x = (
        df.filter(
            (pl.col("year") == 2025)
            & (pl.col("cases") > 0)
            & (pl.col("fips").str.len_chars() == 5)
        )
        .join(has, on="fips", how="left")
        .with_columns(pl.col("has_school").fill_null(False))
        .sort("fips")
    )
    st = (
        x.group_by("state")
        .agg(n=pl.len(), w=pl.col("has_school").sum())
        .sort("state")
    )
    print(
        f"county-years: {x.height} (with {int(x['has_school'].sum())}, without {int((~x['has_school']).sum())}); "
        f"states: {st.height} (with {st.filter(pl.col('w') > 0).height}, without {st.filter(pl.col('w') == 0).height}, "
        f"mixed {st.filter((pl.col('w') > 0) & (pl.col('w') < pl.col('n'))).height})"
    )

    rows = []
    for lab, c in VARIABLES:
        d = x.filter(pl.col(c).is_not_null())
        v, g, s = (
            d[c].to_numpy().astype(float),
            d["has_school"].to_numpy(),
            d["state"].to_numpy(),
        )
        a, b = v[g], v[~g]
        smd = (a.mean() - b.mean()) / np.sqrt(
            (a.var(ddof=1) + b.var(ddof=1)) / 2
        )
        u, z, p_perm, _ = state_permutation_mwu(v, g, s)
        rows.append(
            dict(
                variable=lab,
                n_with=len(a),
                n_without=len(b),
                mean_with=a.mean(),
                median_with=np.median(a),
                mean_without=b.mean(),
                median_without=np.median(b),
                smd=smd,
                mwu_U=u,
                mwu_z=z,
                p_mwu_naive=stats.mannwhitneyu(a, b).pvalue,
                p_perm_state=p_perm,
            )
        )
    table = pl.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "school_data_balance_permutation.csv")
    table.write_csv(out)
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=4
    ):
        print(table)
    print(f"{N_PERM} state-level permutations, seed {SEED}; wrote {out}")
