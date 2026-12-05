"""
The rows of the part year (the outbreak year whose case file stops before the
year ends) whose count is a lower bound, and the likelihood term of such a
row.

A place that had cases in the last months of the case file may still be
having them, so its count so far says only that its final outbreak size is at
least that: the row is censored from below. A place of the file with no case
in those months is taken as finished, and its count is its size. A place whose
activity the file cannot tell (it is not in the file, or it has a case without
a month) is censored too: nothing says it is finished.
"""

import jax
import jax.numpy as jnp
import polars as pl
from jax.scipy.special import betainc

# a floor inside the log, as the model's Poisson terms use one: the survival
# probability of a count far above its mean can underflow
EPS = 1e-300
# the relative step of the central difference of the gradient in r
STEP = 1e-5

ACTIVE = "active"
QUIET = "quiet"
UNKNOWN = "unknown"


def part_year_status(
    rows: pl.DataFrame, activity: pl.DataFrame, part_year: int
) -> pl.Series:
    """
    What the case file says of each row of `rows` (state, county and year
    columns): ACTIVE (net cases in the recent months), QUIET (a place of the
    file with none, and no case without a month) or UNKNOWN (not in the file,
    or with a case without a month, so it may be recent). `activity` is
    outbreak_size.case_assignments.place_activity. A row of another year is
    null.
    """
    # the case data call New York City Kings (outbreaks.process_outbreaks_df)
    places = activity.with_columns(
        county=pl.col("county").str.replace_all("New York City", "Kings")
    )
    if places.select("state", "county").is_duplicated().any():
        raise ValueError("a place of the case file appears twice")
    joined = rows.select("state", "county", "year").join(
        places, on=["state", "county"], how="left", maintain_order="left"
    )
    status = (
        pl.when(pl.col("recent_cases").is_null())
        .then(pl.lit(UNKNOWN))
        .when(pl.col("recent_cases") > 0)
        .then(pl.lit(ACTIVE))
        .when(pl.col("undated") > 0)
        .then(pl.lit(UNKNOWN))
        .otherwise(pl.lit(QUIET))
    )
    return joined.select(
        pl.when(pl.col("year") == part_year).then(status).alias("status")
    )["status"]


def censored_rows(
    rows: pl.DataFrame, activity: pl.DataFrame, part_year: int
) -> pl.Series:
    """True for the rows of the part year that are not QUIET: their count is a
    lower bound of their final size."""
    status = part_year_status(rows, activity, part_year)
    return (status.is_not_null() & (status != QUIET)).alias("censored")


def log_nb_survival(k, mu, r) -> jax.Array:
    """
    log(P(Y >= k) + EPS) for Y negative binomial with mean mu and
    concentration r (variance mu + mu^2 / r), k a count (k = 0 gives 0, the
    log of a probability of 1). P(Y >= k) is the regularised incomplete beta
    function I_q(k, r) with q = mu / (mu + r).

    JAX has no derivative of the incomplete beta function in its shape
    arguments, so the gradient in r is a central difference (attached with a
    stop_gradient, the value is unchanged); the gradient in mu is the exact
    one. The inputs must be finite for every entry, also for those with k = 0
    (a NaN there would reach the gradient through a `where`): pass mu = 1
    where the term is not used.
    """
    k = jnp.asarray(k, dtype=jnp.result_type(float))
    kk = jnp.maximum(k, 1.0)
    r0 = jax.lax.stop_gradient(r)
    mu0 = jax.lax.stop_gradient(mu)

    def log_survival(m, concentration):
        q = m / (m + concentration)
        return jnp.log(betainc(kk, concentration, q) + EPS)

    d_r = (
        log_survival(mu0, r0 * (1 + STEP)) - log_survival(mu0, r0 * (1 - STEP))
    ) / (2 * STEP * r0)
    value = log_survival(mu, r0) + (r - r0) * jax.lax.stop_gradient(d_r)
    return jnp.where(k > 0, value, 0.0)  # type: ignore
