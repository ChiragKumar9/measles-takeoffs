"""
The cases with imports of the mechanistic model with the outbreaks of several
chains, for a headline of the scripts that score a year of its own (the 2026
table). Every import starts its own independent chain, so after n imports the
outbreak of a seeded place is the sum of n independent Poisson outbreaks with
the mean mu of the place (the mean as predicted), a Poisson with mean n * mu
(mu for a seeded place with no import), and the cases of the place are the n
imported cases plus that outbreak if the place is seeded (the worlds of
future_seeding.draw_seeding and world_cases). The table script of the
validation years (S1) draws and scores the same model with the same formulas
(event_scores.multichain_event_scores ranks the probability of a level of
cases).
"""

import numpy as np


def multichain_expected_case_draws(
    probability, expected_imports, mean_outbreak_size
):
    """
    The expected cases with imports of every draw and place, for ranking the
    places of a model with the outbreaks of several chains: the expected
    imports lambda plus, if the place is seeded (probability p), the mean of
    its outbreak mu * E[max(n, 1)] = mu * (lambda + exp(-lambda)).
    probability, expected_imports: [n_draws, n_places]; mean_outbreak_size:
    [n_places].
    """
    mu = np.asarray(mean_outbreak_size, dtype=float)
    lam = np.asarray(expected_imports, dtype=float)
    return lam + np.asarray(probability) * mu * (lam + np.exp(-lam))


def multichain_expected_cases(
    probability, expected_imports, mean_outbreak_size
):
    """The mean over the draws of multichain_expected_case_draws: the
    expected cases of the places, [n_places]."""
    return multichain_expected_case_draws(
        probability, expected_imports, mean_outbreak_size
    ).mean(axis=0)


def multichain_outbreak_sizes(imports, mean_outbreak_size, rng):
    """
    The outbreak cases of the places seeded in simulated worlds (the worlds of
    the validation figure: a place is seeded with its probability and has
    imports drawn for it) for the model with the outbreaks of several chains:
    Poisson with mean n * mu for n chains. A seeded place whose drawn imports
    are 0 is counted as one chain (it was seeded, so it has an outbreak of
    mean mu). imports: [n_draws, n_places]; mean_outbreak_size: [n_places].
    """
    n = np.maximum(np.asarray(imports), 1)
    return rng.poisson(n * np.asarray(mean_outbreak_size, dtype=float))
