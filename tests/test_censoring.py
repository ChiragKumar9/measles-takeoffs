"""The censored rows of the part year (outbreak_size.censoring)."""

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from scipy.stats import nbinom

from outbreak_size.censoring import (
    ACTIVE,
    EPS,
    QUIET,
    UNKNOWN,
    censored_rows,
    log_nb_survival,
    part_year_status,
)


@pytest.fixture(autouse=True)
def x64():
    """The survival probabilities need double precision (the scripts call
    enable_x64()); put the setting back afterwards."""
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def scipy_log_survival(k, mu, r):
    """log(P(Y >= k) + EPS) of the negative binomial of mean mu and
    concentration r (scipy: n = r, p = r / (r + mu); sf(k - 1) = P(Y >= k))."""
    return np.log(nbinom.sf(k - 1, r, r / (r + mu)) + EPS)


@pytest.mark.parametrize("r", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("mu", [0.5, 3.0, 40.0])
@pytest.mark.parametrize("k", [1, 2, 7, 60, 400])
def test_log_survival_matches_scipy(k, mu, r):
    got = float(log_nb_survival(k, mu, r))
    assert got == pytest.approx(scipy_log_survival(k, mu, r), abs=1e-8)


def test_a_count_of_zero_is_certain():
    assert float(log_nb_survival(0, 5.0, 1.0)) == 0.0


def test_survival_falls_with_the_count_and_rises_with_the_mean():
    counts = np.array([1.0, 5.0, 20.0, 100.0])
    values = np.asarray(log_nb_survival(counts, 10.0, 1.0))
    assert np.all(np.diff(values) < 0)
    means = np.array([2.0, 10.0, 50.0])
    values = np.asarray(log_nb_survival(20.0, means, 1.0))
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("k,mu,r", [(5, 3.0, 1.2), (30, 12.0, 0.7)])
def test_gradients_match_finite_differences(k, mu, r):
    d_mu, d_r = jax.grad(log_nb_survival, argnums=(1, 2))(float(k), mu, r)
    h = 1e-6
    f = lambda m, c: float(log_nb_survival(float(k), m, c))  # noqa: E731
    assert float(d_mu) == pytest.approx(
        (f(mu + h, r) - f(mu - h, r)) / (2 * h), rel=1e-5
    )
    assert float(d_r) == pytest.approx(
        (f(mu, r + h) - f(mu, r - h)) / (2 * h), rel=1e-4
    )


def test_a_count_far_above_its_mean_sits_on_the_floor():
    # P(Y >= 2000) of a mean of 1 is far below 1e-300: the value is the floor
    # and the gradient is finite (zero)
    value = float(log_nb_survival(2000, 1.0, 1.0))
    assert value == pytest.approx(np.log(EPS))
    grads = jax.grad(log_nb_survival, argnums=(1, 2))(2000.0, 1.0, 1.0)
    assert all(np.isfinite(float(g)) for g in grads)


def test_no_nan_reaches_the_gradient_through_a_where():
    """How the model uses it: harmless inputs where a row is not censored."""
    cases = jnp.array([4.0, 9.0, 0.0, 30.0])
    censored = jnp.array([True, False, False, True])

    def total(mu, r):
        survival = log_nb_survival(
            jnp.where(censored, cases, 0.0), jnp.where(censored, mu, 1.0), r
        )
        return jnp.where(censored, survival, -1.0).sum()

    mu = jnp.array([3.0, 1e-9, 1e9, 20.0])
    grads = jax.grad(total, argnums=(0, 1))(mu, 1.5)
    assert np.all(np.isfinite(np.asarray(grads[0])))
    assert np.isfinite(float(grads[1]))
    # the rows that are not censored add nothing to the gradient in mu
    assert float(grads[0][1]) == 0.0 and float(grads[0][2]) == 0.0


def activity(*places):
    return pl.DataFrame(
        places,
        schema=["state", "county", "recent_cases", "undated"],
        orient="row",
    )


def rows(*places):
    return pl.DataFrame(
        places, schema=["state", "county", "year"], orient="row"
    )


def test_status_of_active_quiet_and_unknown_rows():
    act = activity(
        ("A", "Busy", 3, 0),
        ("A", "Finished", 0, 0),
        ("A", "Undated", 0, 1),  # a case without a month: it may be recent
        ("New York", "New York City", 1, 0),
    )
    r = rows(
        ("A", "Busy", 2026),
        ("A", "Finished", 2026),
        ("A", "Undated", 2026),
        ("A", "Missing", 2026),  # not in the file
        ("New York", "Kings", 2026),  # the case data call the city Kings
        ("A", "Busy", 2025),  # another year
    )
    status = part_year_status(r, act, 2026).to_list()
    assert status == [ACTIVE, QUIET, UNKNOWN, UNKNOWN, ACTIVE, None]
    # censored: everything of the part year but the quiet rows
    assert censored_rows(r, act, 2026).to_list() == [
        True,
        False,
        True,
        True,
        True,
        False,
    ]


def test_a_place_with_a_month_and_an_undated_row_is_active_if_recent():
    act = activity(("A", "Busy", 2, 1))
    assert part_year_status(
        rows(("A", "Busy", 2026)), act, 2026
    ).to_list() == [ACTIVE]


def test_rows_keep_their_order_and_count():
    act = activity(("A", "Z", 1, 0), ("A", "B", 0, 0))
    r = rows(("A", "B", 2026), ("A", "Z", 2026), ("A", "B", 2026))
    assert part_year_status(r, act, 2026).to_list() == [QUIET, ACTIVE, QUIET]


def test_a_place_listed_twice_is_refused():
    act = activity(("A", "Busy", 1, 0), ("A", "Busy", 2, 0))
    with pytest.raises(ValueError, match="twice"):
        part_year_status(rows(("A", "Busy", 2026)), act, 2026)
