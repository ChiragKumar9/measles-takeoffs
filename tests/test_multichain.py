import numpy as np

from outbreak_size.multichain import (
    multichain_expected_case_draws,
    multichain_expected_cases,
    multichain_outbreak_sizes,
)


def test_expected_cases_of_a_hand_computed_case():
    # a place seeded for certain (p = 1) with 2 expected imports and an outbreak
    # mean of 3 per chain: the 2 imported cases and 3 * E[max(n, 1)] =
    # 3 * (2 + exp(-2)) outbreak cases; a place that is not seeded has its
    # imports alone, whatever its mean
    expected_imports = np.array([[2.0, 2.0], [2.0, 2.0]])
    probability = np.array([[1.0, 0.0], [1.0, 0.0]])
    got = multichain_expected_cases(
        probability, expected_imports, np.array([3.0, 50.0])
    )
    assert np.allclose(got, [2.0 + 3.0 * (2.0 + np.exp(-2.0)), 2.0])


def test_expected_case_draws_are_the_imports_plus_the_seeded_outbreak():
    probability = np.array([[0.5, 1.0], [0.25, 1.0]])
    lam = np.array([[2.0, 0.0], [4.0, 0.0]])
    mu = np.array([3.0, 1.0])
    got = multichain_expected_case_draws(probability, lam, mu)
    assert np.allclose(
        got,
        [
            [2.0 + 0.5 * 3.0 * (2.0 + np.exp(-2.0)), 1.0],
            [4.0 + 0.25 * 3.0 * (4.0 + np.exp(-4.0)), 1.0],
        ],
    )
    # the mean over the draws is multichain_expected_cases
    assert np.allclose(
        got.mean(axis=0), multichain_expected_cases(probability, lam, mu)
    )


def test_the_expected_cases_are_those_of_the_simulated_worlds():
    from outbreak_size.future_seeding import world_cases

    rng = np.random.default_rng(3)
    n_draws = 400000
    probability = np.full((n_draws, 1), 0.4)
    lam = np.full((n_draws, 1), 1.5)
    seeded = rng.random(probability.shape) < probability
    imports = rng.poisson(lam)
    size = multichain_outbreak_sizes(imports, np.array([2.0]), rng)
    cases = world_cases(size, seeded, imports)[1]
    expected = multichain_expected_case_draws(
        probability, lam, np.array([2.0])
    ).mean()
    assert abs(cases.mean() - expected) < 0.02


def test_seeded_outbreaks_have_n_chains_and_a_seeded_place_without_imports_has_one():
    from outbreak_size.multichain import multichain_outbreak_sizes

    rng = np.random.default_rng(1)
    imports = np.array([[0, 4]] * 200000)
    size = multichain_outbreak_sizes(imports, np.array([2.0, 2.0]), rng)
    assert (
        abs(size[:, 0].mean() - 2.0) < 0.03
    )  # no drawn import: one chain, mean mu
    assert abs(size[:, 1].mean() - 8.0) < 0.05  # four chains: mean 4 * mu
