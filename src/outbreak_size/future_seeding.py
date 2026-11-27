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
  start an outbreak in several counties. rho of a future year is the straight
  line of the years `rho_fit_years`, extended to that year.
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
total, a spread of about 4%, not exactly N_d). The probability that a county
is seeded becomes 1 - exp(-c_d * e), with c_d such
that the expected number of distinct seeded places is rho_d * N_d. Then the
expected cases of a county in a draw are its outbreak size times that
probability plus its imports (outbreak_size.scenario_tables.cases_with_importations).

Every draw has one import level N for each year, the same for all counties,
so that the baseline and every intervention of a draw are seeded alike (the
level of a year is fixed by the seed and the year, whatever the order of the
calls). rho is the trend of its line, the same for every draw.
"""

import functools

import numpy as np
import polars as pl

from outbreak_size.counties_per_import import (
    count_places_with_cases,
    counties_per_import,
    read_case_records,
    read_state_year_imports,
)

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


def import_log_spread(imports_by_year):
    """
    The standard deviation (n - 1) of the log of the change of the imports
    from one year to the next, over all the years of the data, without the
    changes into the COVID years: how much the imports of a year can differ
    from the year before.
    """
    changes = [
        float(np.log(imports_by_year[year] / imports_by_year[year - 1]))
        for year in sorted(imports_by_year)
        if year not in COVID_YEARS and year - 1 in imports_by_year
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


class FutureSeeding:
    """
    The seeding draws of the future years: `seeding(year)` returns the
    probability that each county is seeded and its expected imports, both
    (n_draws, n_counties) for the year, from the importation draws
    `probability` and `counts` (one row per posterior draw, one column per
    county).

    `rho_trend` is the places per import as a function of the year (a
    `trend_line`); `imports` the imports
    of the year the levels are conditioned on (2025: 128) and `imports_log_sd`
    their spread (`import_log_spread`). `imports_spread` False gives every
    draw and year N = `imports`. `seed` makes the levels reproducible.
    """

    def __init__(
        self,
        probability,
        counts,
        rho_trend,
        imports,
        imports_log_sd,
        rho_floor,
        seed,
        imports_spread=True,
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
        self.rho_floor = rho_floor
        self.imports_spread = imports_spread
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
        if not self.imports_spread:
            return np.full(self.n_draws, self.imports_level)
        # the seed is also the third number of the stream: the other streams
        # of the pipeline have two numbers (seed, year) or (seed, year, 3)
        z = np.random.default_rng(
            [self.seed, year, self.seed]
        ).standard_normal(self.n_draws)
        return self.imports_level * np.exp(self.imports_log_sd * z)

    def rho(self, year):
        """rho of every draw in `year`: the straight line, not below the
        floor."""
        trend = max(self.rho_trend(year), self.rho_floor)
        return np.full(self.n_draws, trend)

    def _c(self, year):
        """c of every draw: the root of (places seeded by the draw's own
        probabilities)(c) = rho_d * N_d, found by bisection on log c for each
        draw, so that every draw seeds exactly its own target (a c solved on the
        mean probability would seed 1-2% fewer places on average, the seeding
        probability being concave in the probability). The target is limited to
        SEEDED_FRACTION_CAP of the largest number (the curve of the mean
        probability at the largest c)."""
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
                    -np.expm1(
                        np.exp(middle[rows])[:, None]
                        * self.log_one_minus_p[rows]
                    )
                ).sum(axis=1)
            below = seeded < target
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        return np.exp((low + high) / 2)

    def __call__(self, year):
        if year not in self._cache:
            if year not in self._solved:
                self._solved[year] = self._c(year)
            c = self._solved[year]
            probability = -np.expm1(c[:, None] * self.log_one_minus_p)
            counts = (
                self.counts
                * (self.imports_of(year) / self._expected_imports_total)[
                    :, None
                ]
            )
            self._cache = {year: (probability, counts)}
        return self._cache[year]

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

    def describe(self, year):
        """One line for the log: rho, the imports and the places seeded."""
        probability, _ = self(year)
        return (
            f"{year}: rho {self.rho_trend(year):.2f}, imports "
            f"{np.median(self.imports_of(year)):.0f} (median), places seeded "
            f"{probability.sum(axis=1).mean():.0f} (mean over the draws), "
            f"{100 * self.capped_share[year]:.1f}% of the draws at the cap"
        )


def make_future_seeding(probability, counts, data_dir, settings, seed):
    """
    The FutureSeeding of any set of places with importation draws
    (`probability` and `counts`, one row per posterior draw): rho from the case
    records and the imports (`places_per_import_series`) with the `settings` of
    params.yml (future_seeding): rho_fit_years, imports_year, rho_floor and
    imports_spread. The same `seed` gives every set of places the same import
    level of a year for a draw.
    """
    fit_years = list(settings["rho_fit_years"])
    years = tuple(range(2011, max(fit_years) + 1))
    rho, imports = places_per_import_series(data_dir, years)
    return FutureSeeding(
        probability,
        counts,
        trend_line(rho, fit_years),
        imports[settings["imports_year"]],
        import_log_spread(imports),
        settings["rho_floor"],
        seed,
        imports_spread=settings["imports_spread"],
    )


def load_future_seeding(output_dir, data_dir, settings, seed):
    """The FutureSeeding of the counties of the projections: the importation
    draws of outbreak_size.importation.load_future_importation_draws (their fips
    are `.fips`) with `make_future_seeding`."""
    from outbreak_size.importation import load_future_importation_draws

    probability, counts, fips = load_future_importation_draws(output_dir)
    seeding = make_future_seeding(
        probability, counts, data_dir, settings, seed
    )
    seeding.fips = list(fips)
    return seeding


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


def validation_seeding(probability, counts, data_dir, year, settings, seed):
    """
    The FutureSeeding of a validation year (2022-2025), from what is known
    before the year: the imports of the year before (with the spread of the
    yearly changes of the imports up to then, `import_log_spread`) and the
    places per import of the three years before it (their mean), so that
    nothing of the year being simulated enters its worlds. `settings` are the
    future_seeding settings of params.yml (rho_floor); `probability` and
    `counts` the importation draws of the places of the year (n_draws,
    n_places).
    """
    rho, imports = places_per_import_series(data_dir, tuple(range(2011, year)))
    rho_before = float(np.mean([rho[year - k] for k in (1, 2, 3)]))
    known = {y: n for y, n in imports.items() if y <= year - 1}
    return FutureSeeding(
        probability,
        counts,
        lambda _year, rho_before=rho_before: rho_before,
        imports[year - 1],
        import_log_spread(known),
        settings["rho_floor"],
        seed,
        imports_spread=True,
    )
