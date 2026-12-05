"""
An exact non-centred form of numpyro's CAR distribution, for the sampler.

numpyro's CAR(loc, correlation=c, conditional_precision=1, adj_matrix=W) is a
Normal(loc, inverse(D - c W)) with D = diag(row sums of W). Its prior depends
on c, so c and the field it describes are strongly tied together in the
posterior and NUTS moves c slowly (a funnel). With B = D^-1/2 W D^-1/2 =
V diag(lam) V^T (computed once from W), the field

    x = loc + D^-1/2 V diag((1 - c lam)^-1/2) z,    z ~ Normal(0, I),

has exactly the same distribution, because its covariance is
D^-1/2 V (I - c Lam)^-1 V^T D^-1/2 = (D^1/2 (I - c B) D^1/2)^-1 = (D - c W)^-1.
The sampler then works on z, whose prior does not depend on c. The model does
not change: same prior, same likelihood, same parameters.

The field keeps its name in the draws: the sampled site is
"<name>_decentered" (z) and "<name>" (x) is stored as a deterministic site.
"""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer.reparam import Reparam


class CARNonCentered(Reparam):
    """
    Reparametrizes a CAR site of a numpyro model through white noise:
    numpyro.handlers.reparam(model, config={"site_name": CARNonCentered(W)}).
    `adjacency` is the symmetric adjacency matrix (dense or scipy sparse) of
    the units of that site, each with at least one neighbour; it must be the
    matrix the CAR distribution is given.
    """

    def __init__(self, adjacency):
        weights = np.asarray(
            adjacency.toarray()
            if hasattr(adjacency, "toarray")
            else adjacency,
            dtype=float,
        )
        degree = weights.sum(axis=1)
        if (degree <= 0).any():
            raise ValueError(
                "every unit needs a neighbour (the models leave the units "
                "without one out of the CAR term)"
            )
        scaled = weights / np.sqrt(np.outer(degree, degree))
        eigenvalues, eigenvectors = np.linalg.eigh(scaled)
        self.num_units = weights.shape[0]
        self.eigenvectors = jnp.asarray(eigenvectors)
        self.eigenvalues = jnp.asarray(eigenvalues)
        self.inverse_sqrt_degree = jnp.asarray(1.0 / np.sqrt(degree))

    def transform(self, white_noise, correlation):
        """The CAR field (with loc 0, conditional precision 1) of the
        white noise `white_noise` (one entry per unit)."""
        return self.inverse_sqrt_degree * (
            self.eigenvectors
            @ (white_noise * (1.0 - correlation * self.eigenvalues) ** -0.5)
        )

    def __call__(self, name, fn, obs):
        if obs is not None:
            raise ValueError("an observed CAR site cannot be reparametrized")
        white_noise = numpyro.sample(
            f"{name}_decentered",
            dist.Normal(jnp.zeros(self.num_units), 1.0).to_event(1),  # type: ignore
        )
        return None, fn.loc + self.transform(white_noise, fn.correlation)


def use_saved_spatial_field(posterior_samples):
    """
    The posterior draws of a non-centred fit, to predict with a model built
    centred (`non_centered_car=False`): the white noise sites are dropped, so
    numpyro's Predictive takes the field that was fitted ("raw_spatial_effect",
    stored with the draws) instead of computing it again from the white noise.

    The white noise belongs to the eigenvectors of the adjacency matrix of the
    process that made the fit. np.linalg.eigh gives eigenvectors with other
    signs, and other bases for repeated eigenvalues, under another number of
    BLAS threads, so a model built in a new process that turns the saved white
    noise into a field gets another field than the fitted one. Draws without
    white noise (a centred fit) are returned as they are. A non-centred fit
    whose field is not stored under the name of its white noise is refused.

    The saved field has one entry per unit, in the order of the fit's units: the
    model that predicts from it must have the same units in the same order
    (`require_fit_units`).
    """
    white_noise = [
        k
        for k in posterior_samples
        if k.endswith("raw_spatial_effect_decentered")
    ]
    for key in white_noise:
        field = key.removesuffix("_decentered")
        # a per-year field keeps the prefix of its year once, its white noise twice
        if not any(
            k == field or k.endswith("/" + field.rsplit("/", 1)[-1])
            for k in posterior_samples
            if k not in white_noise
        ):
            raise ValueError(
                f"the draws have the white noise {key!r} of the CAR field but "
                "not the field itself: fit again"
            )
    return {k: v for k, v in posterior_samples.items() if k not in white_noise}


def require_fit_units(units, fit_units, label):
    """
    The units (counties, in the order of their first row) of the rows to
    predict must be those of the fit, in the same order, because the saved
    spatial field is matched to the units by position.
    """
    units, fit_units = list(units), list(fit_units)
    if units != fit_units:
        first = next(
            (i for i, (a, b) in enumerate(zip(units, fit_units)) if a != b),
            min(len(units), len(fit_units)),
        )
        raise ValueError(
            f"{label}: the counties are not those of the fit in the same order "
            f"({len(units)} against {len(fit_units)}, first difference at "
            f"position {first}): the saved spatial field would go to the wrong counties"
        )
