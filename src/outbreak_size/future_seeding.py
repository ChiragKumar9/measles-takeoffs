"""
The seeding of the future projections: how many places have cases for each
international import, and how many imports there are, in the years the imports
are not known (2026 and later).

The importation model (08) gives each county the probability of at least one
import and the expected number of imports, for the imports of the years up to
2025 (the draws of `load_future_importation_draws`). The projections need two
things the model does not give:

* the places with cases per import, rho (outbreak_size.counties_per_import):
  about 1 until 2024, 1.9 in 2025. The importation model seeds 0.9 places per
  import, the data of the later years show many more, because an import can
  start an outbreak in several counties. rho of 2026 is the straight line of
  the years `rho_fit_years`, extended to 2026, and the later years keep the
  value of 2026 (the line is not extended further). Every draw and year has its
  own rho: a log-normal around that value whose log standard deviation is that
  of the yearly change of rho (the COVID years left out), independent between
  the years.
* the number of imports of the year, N: the imports of 2025 (128) as the
  median, with their year-to-year spread (a log-normal whose log standard
  deviation is that of the yearly change of the imports since 2012, the two
  COVID years left out). Every year has its own N, independent of the other
  years (the yearly imports vary around the level of 2025, they do not carry
  a draw's level forward).

For each posterior draw d the expected imports of every county are multiplied
by N_d over the expected imports of all counties averaged over the draws (the
same divisor for every draw, so the draw-to-draw variation of the importation
model is kept: the total of a draw is N_d times its own total over the mean
total, a spread of about 4%, not exactly N_d). The imports of the year are
placed by these expected imports. The places that rho adds beyond the imports
(rho * N places are seeded, about one per import and the rest extra) are placed
by the expected imports times the local risk of the county: the probability
that a county is seeded is 1 - exp(-c_d * e * w), with e its expected imports,
w its local risk weight (the risk percentile of the county among all counties on
the scale of Figure 4a, by the outbreak size the model predicts for it, over the
mean of the percentiles: a county of the highest risk weighs 2, and a county alone
at the lowest risk weighs 0, so it is never seeded, its probability being 0, though
it keeps its expected imports), and c_d such that the expected
number of distinct seeded places is rho_d * N_d. Without a risk, w is 1 (the
places follow the imports). Then the expected cases of a county in a draw are
its outbreak size times that probability plus its imports
(outbreak_size.scenario_tables.cases_with_importations).

Every draw has one import level N for each year, the same for all counties,
so that the baseline and every intervention of a draw are seeded alike (the
level of a year is fixed by the seed and the year, whatever the order of the
calls). The local risk of the years 2027-2030 is that of the baseline scenario
(the predicted outbreak sizes of the baseline projection, `baseline_risk_by_year`)
for the baseline and every intervention alike, so that an intervention changes
the outbreaks of the places and not where the places are seeded.
"""

import functools
import os

import numpy as np
import polars as pl

from outbreak_size.counties_per_import import (
    count_places_with_cases,
    counties_per_import,
    read_case_records,
    read_state_year_imports,
)
from outbreak_size.ranking import percentile_of_scores
from outbreak_size.samples_io import load_samples

# the seeding probability of a place is below 1 by this much at most
PROBABILITY_CEILING = 1 - 1e-12
# a draw cannot seed more places than 97% of the largest number the importation
# model can seed (as c grows the expected number of seeded places tends to the
# number of counties with a positive probability)
SEEDED_FRACTION_CAP = 0.97
# the root of c is found by this many halvings of the interval of log c (the
# interval is about 15 wide: the error is below 1e-12), a chunk of draws at a time
BISECTION_STEPS = 45
BISECTION_CHUNK = 1000
# the years whose change of the imports from the year before is left out of the
# spread of the imports (the COVID years)
COVID_YEARS = (2020, 2021)
# the third number of the random stream of rho's spread (the streams of the
# pipeline have two numbers (seed, year), or the third number 3, the seed, or one
# of the other constants of the scripts that draw worlds)
RHO_STREAM = 7
# the years of the future projections, whose local risk is that of the baseline
PROJECTION_YEARS = (2027, 2028, 2029, 2030)
# the last year of rho's straight line: the years after it keep its value
RHO_TREND_LAST_YEAR = 2026


@functools.cache
def places_per_import_series(data_dir, years):
    """
    ({year: places with cases per import}, {year: imports}) for `years` (a
    tuple): the places with cases of all the case records (a region of several
    counties is one place) over the international imports of script 08
    (state-level totals).
    """
    places = count_places_with_cases(read_case_records(data_dir))
    state_imports = read_state_year_imports(data_dir)
    imports = {
        int(year): int(n)
        for year, n in state_imports.group_by("year")
        .agg(n=pl.col("imports").sum())
        .iter_rows()
    }
    return counties_per_import(places, imports, years), imports


def import_log_spread(values_by_year):
    """
    The standard deviation (n - 1) of the log of the change of a yearly
    value (the imports, the places per import) from one year to the next,
    over all the years of the data, without the changes into the COVID years:
    how much the value of a year can differ from the year before.
    """
    changes = [
        float(np.log(values_by_year[year] / values_by_year[year - 1]))
        for year in sorted(values_by_year)
        if year not in COVID_YEARS and year - 1 in values_by_year
    ]
    return float(np.std(changes, ddof=1))


def trend_line(values_by_year, fit_years):
    """The least-squares straight line of values by year, as a function of the
    year."""
    x = np.asarray(fit_years, dtype=float)
    y = np.array([values_by_year[int(year)] for year in fit_years])
    slope, intercept = np.polyfit(x, y, 1)
    return lambda year: float(slope * year + intercept)


def seeded_places_curve(probability_mean, n_points=4000):
    """
    (log c, expected number of distinct places seeded) on a grid of c from
    0.001 to 3162, for the seeding probabilities 1 - exp(-c * e) when the mean
    probability of a county at c = 1 is `probability_mean` (a county's
    probability at c is 1 - (1 - p) ** c). The number grows with c. The curve
    gives the range of c that is searched (its ends) and the largest number of
    places that can be seeded (its last value, which the target is capped by);
    the c of each draw is found on the draw's own probabilities (`_c`).
    """
    log_c = np.linspace(np.log(1e-3), np.log(10**3.5), n_points)
    log_one_minus_p = np.log1p(-np.asarray(probability_mean, dtype=float))
    seeded = np.array(
        [(-np.expm1(np.exp(v) * log_one_minus_p)).sum() for v in log_c]
    )
    return log_c, seeded


def risk_weights(risk):
    """The local risk weight of each place: its risk percentile among the
    places on the scale of Figure 4a (outbreak_size.ranking.percentile_of_scores,
    from 0 for the lowest risk to 1 for the highest, places with the same risk
    sharing their average rank) over the mean of those, so that the weights
    average 1 and run from 0 (a place alone at the lowest risk) to 2 (the
    highest). A weight of 0 gives the place a probability of 0 of being seeded
    (`FutureSeeding`: 1 - exp(-c * e * w)), so it has none of the places
    beyond the imports; places that tie at the lowest risk share an average
    rank and weigh more than 0. `risk` is a number for each place
    (n_places,), the outbreak size predicted for it."""
    risk = np.asarray(risk, dtype=np.float64)
    percentile = percentile_of_scores(risk) / 100
    return percentile / percentile.mean()


def baseline_risk_by_year(output_dir, prior_sd):
    """{year: the mean over the draws of the outbreak size of each county} of
    the baseline scenario of the years 2027-2030, from the projection draws of
    the fit with the globals prior sd `prior_sd`: the local risk that
    places the seeds of the future years (`FutureSeeding`, `risk_by_year`)."""
    return {
        year: np.asarray(
            load_samples(
                os.path.join(
                    output_dir,
                    f"risk_projections_baseline_{year}_globals_prior_sd={prior_sd}.npz",
                )
            )
        ).mean(axis=0)
        for year in PROJECTION_YEARS
    }


class FutureSeeding:
    """
    The seeding draws of the future years: `seeding(year)` returns the
    probability that each county is seeded and its expected imports, both
    (n_draws, n_counties) for the year, from the importation draws
    `probability` and `counts` (one row per posterior draw, one column per
    county).

    `rho_trend` is the places per import as a function of the year (a
    `trend_line`); `rho_log_sd` the log standard deviation of the rho of a
    draw around it (0: every draw has the trend); `imports` the imports
    of the year the levels are conditioned on (2025: 128) and `imports_log_sd`
    their spread (`import_log_spread`). `imports_spread` False gives every
    draw and year N = `imports`. `seed` makes the levels reproducible.
    `risk_by_year` ({year: the risk of each county, (n_counties,)}, none by
    default) places the places beyond the imports of those years by that risk
    (see the module); `seeding(year, risk)` takes the risk of a call that is
    not in it, and a year without risk is seeded by the imports alone.
    `imports_multiplier` ({year: factor}, none by default) multiplies the
    imports N of those years (a sensitivity analysis of rising imports); the
    places seeded (rho * N) and the expected imports follow N, and a year not
    in it keeps its N.
    """

    # the fips of the columns, set by load_future_seeding
    fips: list[str]

    def __init__(
        self,
        probability,
        counts,
        rho_trend,
        imports,
        imports_log_sd,
        seed,
        imports_spread=True,
        imports_multiplier=None,
        rho_log_sd=0.0,
        risk_by_year=None,
    ):
        probability = np.clip(
            np.asarray(probability, dtype=np.float64), 0.0, PROBABILITY_CEILING
        )
        self.counts = np.asarray(counts, dtype=np.float64)
        self.n_draws, self.n_counties = probability.shape
        mean_probability = probability.mean(axis=0)
        self.log_one_minus_p = np.log1p(-probability)
        del probability
        self.rho_trend = rho_trend
        self.rho_log_sd = rho_log_sd
        self.risk_by_year = dict(risk_by_year or {})
        self.imports_spread = imports_spread
        self.imports_multiplier = dict(imports_multiplier or {})
        self.seed = seed
        self.imports_level = float(imports)
        self.imports_log_sd = imports_log_sd
        # the curve of the expected number of places seeded against c, for the
        # mean probability over the draws
        self._log_c, self._seeded = seeded_places_curve(mean_probability)
        self._expected_imports_total = float(self.counts.mean(axis=0).sum())
        self._cache = {}
        # the c of every year solved so far (n_draws numbers a year; the big
        # arrays of the probabilities and counts are kept for the last year only)
        self._solved = {}
        self.capped_share = {}

    def imports_of(self, year):
        """The imports N of every draw in `year`: the level of 2025 times a
        log-normal factor, drawn for the year alone (from the seed and the
        year, so a year has the same levels in every call and for every
        scenario, and two years have independent ones)."""
        factor = self.imports_multiplier.get(year, 1.0)
        if not self.imports_spread:
            return factor * np.full(self.n_draws, self.imports_level)
        # the seed is also the third number of the stream: the other streams
        # of the pipeline have two numbers (seed, year) or (seed, year, 3)
        z = np.random.default_rng(
            [self.seed, year, self.seed]
        ).standard_normal(self.n_draws)
        return factor * self.imports_level * np.exp(self.imports_log_sd * z)

    def rho(self, year):
        """rho of every draw in `year`: the straight line times a log-normal
        factor drawn for the year alone (as the imports: the same in every
        call, independent between the years)."""
        trend = self.rho_trend(year)
        if not self.rho_log_sd:
            return np.full(self.n_draws, trend)
        z = np.random.default_rng(
            [self.seed, year, RHO_STREAM]
        ).standard_normal(self.n_draws)
        return trend * np.exp(self.rho_log_sd * z)

    def _hazard(self, risk):
        """(n_draws, n_counties): the expected imports of every draw and
        county (as the importation model's probability gives them) times the
        county's risk weight, or the expected imports alone without a risk."""
        hazard = -self.log_one_minus_p
        if risk is not None:
            hazard = hazard * risk_weights(risk)[None, :]
        return hazard

    def _c(self, year, hazard):
        """c of every draw: the root of (places seeded by the draw's own
        probabilities 1 - exp(-c * hazard))(c) = rho_d * N_d, found by
        bisection on log c for each draw, so that every draw seeds exactly its
        own target (a c solved on the mean probability would seed 1-2% fewer
        places on average, the seeding probability being concave in the
        probability). The target is limited to SEEDED_FRACTION_CAP of the
        largest number (the curve of the mean probability at the largest c)."""
        target = self.rho(year) * self.imports_of(year)
        limit = SEEDED_FRACTION_CAP * self._seeded[-1]
        self.capped_share[year] = float((target > limit).mean())
        target = np.minimum(target, limit)
        low = np.full(self.n_draws, self._log_c[0])
        high = np.full(self.n_draws, self._log_c[-1])
        for _ in range(BISECTION_STEPS):
            middle = (low + high) / 2
            seeded = np.empty(self.n_draws)
            for start in range(0, self.n_draws, BISECTION_CHUNK):
                rows = slice(start, start + BISECTION_CHUNK)
                seeded[rows] = (
                    -np.expm1(-np.exp(middle[rows])[:, None] * hazard[rows])
                ).sum(axis=1)
            below = seeded < target
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        return np.exp((low + high) / 2)

    def __call__(self, year, risk=None):
        """(probability, counts) of every draw and county in `year`; `risk`
        is the risk that places the places beyond the imports, if it is not
        that of `risk_by_year`."""
        if risk is None:
            risk = self.risk_by_year.get(year)
        key = (year, None if risk is None else np.asarray(risk).tobytes())
        if key not in self._cache:
            hazard = self._hazard(risk)
            if key not in self._solved:
                self._solved[key] = self._c(year, hazard)
            probability = -np.expm1(-self._solved[key][:, None] * hazard)
            counts = (
                self.counts
                * (self.imports_of(year) / self._expected_imports_total)[
                    :, None
                ]
            )
            self._cache = {key: (probability, counts)}
        return self._cache[key]

    def import_probability(self):
        """The probability that each county has at least one international
        import, (n_draws, n_counties), when the imports are those of the year
        the levels are conditioned on (2025: 128, with no spread between
        draws): 1 - exp(log(1 - p) * imports / mean total expected imports).
        No places per import (rho) is used and it is the same in every year."""
        return -np.expm1(
            self.log_one_minus_p
            * self.imports_level
            / self._expected_imports_total
        )

    def describe(self, year, risk=None):
        """One line for the log: rho, the imports and the places seeded (with
        the `risk` of the call, see `__call__`)."""
        probability, _ = self(year, risk)
        return (
            f"{year}: rho {np.median(self.rho(year)):.2f} (median), imports "
            f"{np.median(self.imports_of(year)):.0f} (median), places seeded "
            f"{probability.sum(axis=1).mean():.0f} (mean over the draws), "
            f"{100 * self.capped_share[year]:.1f}% of the draws at the cap"
        )


def make_future_seeding(
    probability,
    counts,
    data_dir,
    settings,
    seed,
    imports_multiplier=None,
    risk_by_year=None,
):
    """
    The FutureSeeding of any set of places with importation draws
    (`probability` and `counts`, one row per posterior draw): rho from the case
    records and the imports (`places_per_import_series`) with the `settings` of
    params.yml (future_seeding): rho_fit_years and imports_year. The same `seed`
    gives every set of places the same import and rho levels of a year for a
    draw. `imports_multiplier` and `risk_by_year` are those of FutureSeeding.
    """
    fit_years = list(settings["rho_fit_years"])
    years = tuple(range(2011, max(fit_years) + 1))
    rho, imports = places_per_import_series(data_dir, years)
    line = trend_line(rho, fit_years)
    return FutureSeeding(
        probability,
        counts,
        lambda year: line(min(year, RHO_TREND_LAST_YEAR)),
        imports[settings["imports_year"]],
        import_log_spread(imports),
        seed,
        imports_multiplier=imports_multiplier,
        rho_log_sd=import_log_spread(rho),
        risk_by_year=risk_by_year,
    )


def load_future_seeding(output_dir, data_dir, settings, seed, risk_by_year):
    """The FutureSeeding of the counties of the projections: the importation
    draws of outbreak_size.importation.load_future_importation_draws (their fips
    are `.fips`) with `make_future_seeding`. `risk_by_year` is the local risk of
    the years 2027-2030 (`baseline_risk_by_year` of the fit whose projections
    are analysed, or the outbreak sizes of another model's baseline)."""
    from outbreak_size.importation import load_future_importation_draws

    probability, counts, fips = load_future_importation_draws(output_dir)
    assert all(len(r) == len(fips) for r in risk_by_year.values()), (
        "the local risk and the importation draws have different counties"
    )
    seeding = make_future_seeding(
        probability,
        counts,
        data_dir,
        settings,
        seed,
        risk_by_year=risk_by_year,
    )
    seeding.fips = list(fips)
    return seeding


# the third number of the random stream of the county-level worlds of a year
# (the other streams of a year have the third numbers 2, 3 and 7 or constants
# of the scripts that draw worlds)
COUNTY_WORLDS_STREAM = 5


def county_scoring_seeding(
    year, probability, counts, data_dir, settings, seed, risk=None
):
    """
    (probability, counts) of the places in the county-level scoring of `year`:
    the importation model of script 08 as it is up to the last year of the
    imports (`imports_year`), and for the later year the seeding of the
    projections (`FutureSeeding`, the imports and rho of the year with the
    places beyond the imports placed by `risk`, the outbreak size the scored
    model predicts for each place), so that the county scoring of a year and its
    national totals are seeded alike. `probability` and `counts` are the
    importation draws of the places, (n_draws, n_places).
    """
    if year <= settings["imports_year"]:
        return probability, counts
    seeding = make_future_seeding(
        probability, counts, data_dir, settings, seed
    )
    return seeding(year, risk=risk)


def county_worlds(probability, counts, seed, year):
    """
    The simulated worlds of the places of `year` for the county-level scoring
    of a model, seeded by `probability` and `counts` (`county_scoring_seeding`):
    which places are seeded and the imports, both (n_draws, n_places), as in
    the national totals (`draw_seeding`). The cases of a model in these worlds
    are `world_cases(size, seeded, imports)[1]`. The worlds are the same in
    every call of a year with the same `counts`, so the models of a year share
    their imports (a model with its own probabilities has its own places
    seeded).
    """
    return draw_seeding(
        probability,
        counts,
        np.random.default_rng([seed, year, COUNTY_WORLDS_STREAM]),
    )


def seeded_total_draws(size, probability, counts, rng):
    """
    Draws of the cases of a year in all the places together: in each draw a
    place is seeded with its `probability` (and then has its outbreak `size`)
    and the imports are Poisson with the sum of the expected imports of the
    places. `size`, `probability` and `counts` are (n_draws, n_places); `rng`
    is a numpy Generator. Returns (n_draws,) cases.
    """
    seeded = rng.random(probability.shape) < probability
    imports = rng.poisson(np.asarray(counts).sum(axis=1))
    return np.where(seeded, size, 0.0).sum(axis=1) + imports


def draw_seeding(probability, counts, rng):
    """
    One simulated world per draw: which places are seeded (with their
    `probability`) and their imports (Poisson with `counts`, the expected
    imports of each place), both (n_draws, n_places). The outbreak cases of a
    world are the outbreak `size` of the seeded places and the cases with
    imports those plus the imports (`world_cases`). Summed over the places
    this is the distribution of `seeded_total_draws`, kept place by place so
    that the places can be ranked. `rng` is a numpy Generator: the places
    seeded are drawn first, then the imports.
    """
    seeded = rng.random(probability.shape) < probability
    imports = rng.poisson(counts)
    return seeded, imports


def world_cases(size, seeded, imports):
    """(outbreak cases, cases with imports) of the simulated worlds: a seeded
    place has its outbreak `size` and every place its imports; all
    (n_draws, n_places)."""
    outbreak = np.where(seeded, size, 0.0)
    return outbreak, outbreak + imports
