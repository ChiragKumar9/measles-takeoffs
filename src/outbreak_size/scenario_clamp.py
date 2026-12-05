"""
The cap of the interventions of the policy figure: an intervention never has
more cases than its scenario in the counties it treats.

The runs of script 11 share their random numbers, so an intervention and its
scenario differ only in the vaccination covariates of the counties the
intervention changes, yet in some draws a treated county has more cases than in
its scenario, because the sampled effect of a covariate is not positive in every
draw. `cap_to_scenario` holds the draws of an intervention to its scenario's:
in a county whose covariates the intervention changes, its draws are at most
those of the same county in the same scenario without it; in every other
county its draws are the scenario's, so nothing is averted there. The scenario
is used as its script saved it (the scenarios are not ordered by coverage).
`treated_counties` finds the counties an intervention changes.
"""

import numpy as np

# coverage (percentage points) that counts as the same
SAME_COVERAGE = 1e-9


# the covariates of the model that vaccination changes, and the sign of "more protective"
# (higher coverage, lower nonmedical and medical exemptions)
PROTECTIVE = {
    "estimated_mmr_cov": 1.0,
    "nonmed_exempt_pct": -1.0,
    "med_exempt_pct": -1.0,
}


def treated_counties(run, scenario, tol=SAME_COVERAGE):
    """
    The counties whose covariates an intervention changes: a boolean per county,
    from the covariates of the intervention's rows and of its scenario's rows
    (each {column of PROTECTIVE: (n_counties,)}). Raises if a county is less
    protective than in the scenario in any covariate: the cap of an
    intervention (`cap_to_scenario`) is for runs that only protect.
    """
    changed = None
    for column, sign in PROTECTIVE.items():
        delta = sign * (
            np.asarray(run[column], dtype=np.float64)
            - np.asarray(scenario[column], dtype=np.float64)
        )
        if (delta < -tol).any():
            raise ValueError(
                f"{column} is less protective than the scenario's in {int((delta < -tol).sum())} counties"
            )
        changed = delta > tol if changed is None else changed | (delta > tol)
    return changed


def cap_to_scenario(draws, scenario_draws, treated, dtype=np.float32):
    """
    The draws of an intervention held to its scenario's: in the `treated`
    counties (n_counties booleans, from `treated_counties`) at most the cases of
    the same county, draw by draw, in `scenario_draws` (the scenario without the
    intervention, as its script saved it); in every other county exactly
    the scenario's. `draws` and `scenario_draws` are (n_draws, n_counties).
    Returns a new array of type `dtype`.
    """
    if np.shape(draws) != np.shape(scenario_draws):
        raise ValueError(
            f"the intervention has draws of shape {np.shape(draws)} but its scenario has {np.shape(scenario_draws)}"
        )
    treated = np.asarray(treated, dtype=bool)
    out = np.array(scenario_draws, dtype=dtype)
    if treated.shape != (out.shape[1],):
        raise ValueError("treated needs one value per county")
    out[:, treated] = np.minimum(
        np.asarray(draws)[:, treated].astype(dtype), out[:, treated]
    )
    return out
