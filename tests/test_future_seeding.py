import numpy as np
import pytest

from outbreak_size import future_seeding
from outbreak_size.future_seeding import (
    FutureSeeding,
    baseline_risk_by_year,
    county_scoring_seeding,
    county_worlds,
    draw_seeding,
    import_log_spread,
    make_future_seeding,
    risk_weights,
    trend_line,
    world_cases,
)
from outbreak_size.samples_io import save_samples


def test_import_spread_is_the_sd_of_the_log_yearly_change_without_the_covid_years():
    # the changes into 2013, 2014 and 2015 are ln 2, ln 0.5 and ln 4; the
    # changes into 2020 and 2021 (x100 and x0.01) are left out
    imports = {
        2012: 10,
        2013: 20,
        2014: 10,
        2015: 40,
        2019: 40,
        2020: 4000,
        2021: 40,
    }
    imports[2016] = 40
    expected = np.std([np.log(2), np.log(0.5), np.log(4), 0.0], ddof=1)
    # 2012 has no year before it in the data, 2016 is a change of 1, 2019 a
    # change of 1 from 2018 which is missing: not counted
    assert import_log_spread(imports) == pytest.approx(expected)


def test_trend_line_is_the_least_squares_line_of_the_years():
    # 1, 2, 6 at 2021-2023: the line 3 + 2.5 (year - 2022)
    line = trend_line({2021: 1.0, 2022: 2.0, 2023: 6.0}, [2021, 2022, 2023])
    assert line(2022) == pytest.approx(3.0)
    assert line(2024) == pytest.approx(8.0)


def flat_line(value):
    return trend_line(
        {2021: value, 2022: value, 2023: value}, [2021, 2022, 2023]
    )


def seeding_of(p, e, rho, imports, spread=False, n_draws=3, seed=1):
    probability = np.tile(np.array(p, dtype=float), (n_draws, 1))
    counts = np.tile(np.array(e, dtype=float), (n_draws, 1))
    return FutureSeeding(
        probability,
        counts,
        flat_line(rho),
        imports,
        0.5,
        seed,
        imports_spread=spread,
    )


def test_two_places_of_probability_a_half_and_one_and_a_half_expected_places():
    # 8 imports and rho = 0.1875 ask for 1.5 expected places; the probabilities
    # 1 - 0.5 ** c of the two counties add up to 1.5 at c = 2, so each is 0.75;
    # the expected imports [1, 3] (sum 4) are rescaled to 8 imports: [2, 6]
    seeding = seeding_of([0.5, 0.5], [1.0, 3.0], rho=0.1875, imports=8)
    probability, counts = seeding(2027)
    assert probability == pytest.approx(np.full((3, 2), 0.75), abs=1e-4)
    assert counts == pytest.approx(np.tile([2.0, 6.0], (3, 1)))
    assert seeding.capped_share[2027] == 0.0


def test_the_import_probability_scales_the_imports_and_ignores_rho():
    # expected imports sum to 4, the imports are 8: the scale is 2, so a
    # probability p becomes 1 - (1 - p) ** 2: 0.5 -> 0.75 and 0.2 -> 0.36
    # (neither rho nor the spread of the imports between draws changes it)
    for rho, spread in ((0.1875, False), (5.0, False), (0.1875, True)):
        seeding = seeding_of(
            [0.5, 0.2], [1.0, 3.0], rho=rho, imports=8, spread=spread
        )
        assert seeding.import_probability() == pytest.approx(
            np.tile([0.75, 0.36], (3, 1))
        )


def test_a_target_above_the_97_percent_cap_is_capped_and_reported():
    # two places can be seeded at most (limit 0.97 * 2 = 1.94): 8 imports at
    # rho = 5 ask for 40
    seeding = seeding_of([0.5, 0.5], [1.0, 3.0], rho=5.0, imports=8)
    probability, _ = seeding(2027)
    assert probability.sum(axis=1) == pytest.approx([1.94] * 3, abs=1e-3)
    assert seeding.capped_share[2027] == 1.0


def imports_spread_seeding(n_draws=4000, seed=1):
    return seeding_of(
        [0.5, 0.5],
        [1.0, 3.0],
        rho=0.1875,
        imports=8,
        spread=True,
        n_draws=n_draws,
        seed=seed,
    )


def test_the_spread_gives_each_draw_and_year_its_own_import_level():
    # the level of a year is independent of the other years' levels in the same
    # draw
    seeding = imports_spread_seeding()
    levels = {year: seeding.imports_of(year) for year in (2027, 2028, 2029)}
    for year, level in levels.items():
        assert np.median(level) == pytest.approx(8.0, rel=0.05)
        assert np.log(level).std() == pytest.approx(0.5, rel=0.05)
    log_2027, log_2028 = np.log(levels[2027]), np.log(levels[2028])
    assert abs(np.corrcoef(log_2027, log_2028)[0, 1]) < 0.05
    # and the counts carry the level of their year
    _, counts_2027 = seeding(2027)
    _, counts_2028 = seeding(2028)
    assert counts_2027.sum(axis=1) == pytest.approx(levels[2027])
    assert counts_2028.sum(axis=1) == pytest.approx(levels[2028])


def test_the_level_of_a_year_does_not_depend_on_the_calls_made_before():
    first = imports_spread_seeding()
    second = imports_spread_seeding()
    first(2027), first(2030)
    # another order of years, and the cache of the years in between
    assert second.imports_of(2030) == pytest.approx(first.imports_of(2030))
    assert second.imports_of(2027) == pytest.approx(first.imports_of(2027))
    # the same year and seed always give the same levels: the baseline and an
    # intervention of the year are seeded alike
    assert first.imports_of(2027) == pytest.approx(first.imports_of(2027))
    # another seed gives other levels
    other = imports_spread_seeding(seed=2)
    assert not np.allclose(other.imports_of(2027), first.imports_of(2027))


def test_without_the_spread_every_draw_and_year_has_the_level_of_2025():
    seeding = seeding_of([0.5, 0.5], [1.0, 3.0], rho=0.1875, imports=8)
    assert seeding.imports_of(2027) == pytest.approx([8.0] * 3)
    assert seeding.imports_of(2030) == pytest.approx([8.0] * 3)


def test_independent_years_narrow_the_total_over_the_years():
    # the total imports of four years: independent levels add up to a spread
    # about half of that of one level counted four times
    seeding = imports_spread_seeding(n_draws=20000)
    years = (2027, 2028, 2029, 2030)
    independent = sum(seeding.imports_of(year) for year in years)
    shared = 4 * seeding.imports_of(2027)
    assert np.mean(independent) == pytest.approx(np.mean(shared), rel=0.03)
    assert np.log(independent).std() < 0.6 * np.log(shared).std()


def test_the_same_seed_gives_the_same_draws():
    a = seeding_of([0.3, 0.6], [1.0, 2.0], 0.5, 8, spread=True, seed=7)(2027)
    b = seeding_of([0.3, 0.6], [1.0, 2.0], 0.5, 8, spread=True, seed=7)(2027)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_rho_is_the_trend_of_its_line_for_every_draw_and_year():
    years = [2021, 2022, 2023, 2024, 2025]
    line = trend_line(dict(zip(years, [1.0, 2.0, 2.0, 3.0, 2.5])), years)
    seeding = FutureSeeding(
        np.full((50, 2), 0.5), np.ones((50, 2)), line, 8, 0.5, 1
    )
    for year in (2027, 2030):
        assert seeding.rho(year) == pytest.approx(np.full(50, line(year)))


def test_total_draws_are_the_sizes_of_the_seeded_places_plus_poisson_imports():
    from outbreak_size.future_seeding import seeded_total_draws

    # probability 1 and 0: only the first place is seeded, its size 10 counts;
    # the expected imports 3 + 1 = 4 give a mean of 4
    size = np.full((5000, 2), 10.0)
    probability = np.tile([1.0, 0.0], (5000, 1))
    counts = np.tile([3.0, 1.0], (5000, 1))
    totals = seeded_total_draws(
        size, probability, counts, np.random.default_rng(1)
    )
    assert totals.mean() == pytest.approx(14.0, abs=0.1)
    assert totals.min() >= 10.0


def test_every_draw_seeds_exactly_its_own_target_whatever_its_probabilities():
    # three draws with different probabilities (the mean over the draws is
    # [0.533, 0.433]); 8 imports and rho = 0.15 ask for 1.2 expected places in
    # each draw: a c solved on the mean probability would miss it in each draw
    p = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.7]])
    seeding = FutureSeeding(
        p,
        np.ones((3, 2)),
        flat_line(0.15),
        8,
        0.5,
        1,
        imports_spread=False,
    )
    probability, _ = seeding(2027)
    assert probability.sum(axis=1) == pytest.approx([1.2, 1.2, 1.2], abs=1e-9)


def test_a_year_is_solved_once_whatever_the_order_of_the_years():
    seeding = imports_spread_seeding(n_draws=200)
    calls = []
    solve = seeding._c
    seeding._c = lambda year, hazard: calls.append(year) or solve(year, hazard)
    first = seeding(2027)
    seeding(2028)
    again = seeding(2027)  # the arrays of 2027 are rebuilt from its stored c
    seeding(2028)
    assert calls == [2027, 2028]
    assert again[0] == pytest.approx(first[0]) and again[1] == pytest.approx(
        first[1]
    )
    assert set(seeding.capped_share) == {
        2027,
        2028,
    }  # kept for every year solved


def test_a_world_has_the_outbreak_size_of_the_seeded_places_and_every_places_imports():
    size = np.array([[5.0, 7.0, 9.0], [5.0, 7.0, 9.0]])
    seeded = np.array([[True, False, True], [False, False, True]])
    imports = np.array([[1, 2, 0], [0, 3, 1]])
    outbreak, total = world_cases(size, seeded, imports)
    assert outbreak.tolist() == [[5.0, 0.0, 9.0], [0.0, 0.0, 9.0]]
    assert total.tolist() == [[6.0, 2.0, 9.0], [0.0, 3.0, 10.0]]


def test_the_seeding_draws_follow_their_probability_and_expected_imports():
    rng = np.random.default_rng(0)
    probability = np.array([[0.0, 0.25, 1.0]] * 20000)
    counts = np.array([[0.0, 0.5, 3.0]] * 20000)
    seeded, imports = draw_seeding(probability, counts, rng)
    assert seeded.shape == imports.shape == (20000, 3)
    assert seeded.mean(axis=0) == pytest.approx([0.0, 0.25, 1.0], abs=0.02)
    assert imports.mean(axis=0) == pytest.approx([0.0, 0.5, 3.0], abs=0.05)
    # the same generator state gives the same worlds
    again = draw_seeding(probability, counts, np.random.default_rng(0))
    assert (again[0] == seeded).all() and (again[1] == imports).all()


def test_an_imports_multiplier_scales_the_imports_and_the_expected_imports_of_its_years():
    p, e = [0.2, 0.4, 0.1], [0.3, 0.6, 0.2]
    base = seeding_of(p, e, rho=1.0, imports=0.5, spread=True, n_draws=5)
    probability = np.tile(np.array(p, dtype=float), (5, 1))
    counts = np.tile(np.array(e, dtype=float), (5, 1))
    scaled = FutureSeeding(
        probability,
        counts,
        flat_line(1.0),
        0.5,
        0.5,
        1,
        imports_spread=True,
        imports_multiplier={2028: 2.0},
    )
    # the years not in the multiplier are untouched, exactly
    assert np.array_equal(scaled.imports_of(2027), base.imports_of(2027))
    assert np.array_equal(scaled(2027)[0], base(2027)[0])
    assert np.array_equal(scaled(2027)[1], base(2027)[1])
    # the imports of 2028 are twice the baseline's (the same draws), and so are the expected imports
    assert np.allclose(scaled.imports_of(2028), 2.0 * base.imports_of(2028))
    assert np.allclose(scaled(2028)[1], 2.0 * base(2028)[1])
    # more places are seeded when there are more imports
    assert (scaled(2028)[0].sum(axis=1) > base(2028)[0].sum(axis=1)).all()
    # without the spread every draw has exactly N times the factor
    flat = FutureSeeding(
        probability,
        counts,
        flat_line(1.0),
        10.0,
        0.5,
        1,
        imports_spread=False,
        imports_multiplier={2030: 1.5},
    )
    assert np.allclose(flat.imports_of(2030), 15.0)
    assert np.allclose(flat.imports_of(2029), 10.0)


def rho_spread_seeding(n_draws=4000, seed=1):
    return FutureSeeding(
        np.full((n_draws, 2), 0.5),
        np.ones((n_draws, 2)),
        flat_line(2.0),
        8,
        0.5,
        seed,
        rho_log_sd=0.4,
    )


def test_rho_with_a_spread_is_log_normal_around_the_trend_and_independent_between_years():
    seeding = rho_spread_seeding()
    rho = {year: seeding.rho(year) for year in (2027, 2028)}
    for level in rho.values():
        assert np.median(level) == pytest.approx(2.0, rel=0.05)
        assert np.log(level).std() == pytest.approx(0.4, rel=0.05)
    assert abs(np.corrcoef(np.log(rho[2027]), np.log(rho[2028]))[0, 1]) < 0.05
    # the same in every call, not the same as the imports' draws
    assert seeding.rho(2027) == pytest.approx(rho_spread_seeding().rho(2027))
    assert not np.allclose(
        np.log(rho[2027]) / 0.4,
        np.log(seeding.imports_of(2027) / 8) / 0.5,
    )


def test_a_draw_seeds_its_own_rho_times_its_own_imports():
    seeding = rho_spread_seeding(n_draws=50)
    probability, _ = seeding(2027)
    target = np.minimum(seeding.rho(2027) * seeding.imports_of(2027), 1.94)
    assert probability.sum(axis=1) == pytest.approx(target, abs=1e-6)


def test_the_risk_weights_are_the_percentiles_of_figure_4a_over_their_mean():
    # percentiles (rank - 1) / 3 of [1, 5, 2, 9]: 0, 2/3, 1/3, 1 (mean 0.5), so the
    # weights run from 0 to 2; a tie shares its average rank
    assert risk_weights([1.0, 5.0, 2.0, 9.0]) == pytest.approx(
        [0.0, 4 / 3, 2 / 3, 2.0]
    )
    # ranks 1.5, 1.5, 3 -> (rank - 1) / 2 = 0.25, 0.25, 1 (mean 0.5)
    assert risk_weights([3.0, 3.0, 8.0]) == pytest.approx([0.5, 0.5, 2.0])
    assert risk_weights([3.0, 3.0, 8.0]).mean() == pytest.approx(1.0)
    # the percentile of Figure 4a (outbreak_size.ranking)
    from outbreak_size.ranking import percentile_of_scores

    risk = [4.0, 1.0, 7.0, 7.0, 2.0]
    weights = risk_weights(risk)
    assert weights == pytest.approx(
        np.array(percentile_of_scores(risk))
        / percentile_of_scores(risk).mean()
    )


def test_the_places_beyond_the_imports_follow_the_local_risk():
    # two places with the same imports, risks 0 and 1: the percentiles of Figure 4a
    # are 0 and 1, so the weights are 0 and 2: the place at the lowest risk has none
    # of the places beyond the imports and the highest has the one expected place
    # (8 imports, rho 0.125): the probabilities are 0 and 1
    def seeding_with(risk_by_year):
        return FutureSeeding(
            np.full((3, 2), 0.5),
            np.ones((3, 2)),
            flat_line(0.125),
            8,
            0.5,
            1,
            imports_spread=False,
            risk_by_year=risk_by_year,
        )

    probability, counts = seeding_with({2027: np.array([0.0, 1.0])})(2027)
    assert probability == pytest.approx(np.tile([0.0, 1.0], (3, 1)), abs=1e-6)
    assert probability.sum(axis=1) == pytest.approx([1.0] * 3, abs=1e-9)
    # the imports are placed by the expected imports alone
    assert counts == pytest.approx(np.full((3, 2), 4.0))
    # a year without risk, and a risk with equal values, follow the imports
    without = seeding_with({})(2028)[0]
    assert without == pytest.approx(np.full((3, 2), 0.5), abs=1e-6)
    equal = seeding_with({2027: np.array([4.0, 4.0])})(2027)[0]
    assert equal == pytest.approx(without, abs=1e-6)
    # the risk of a call replaces that of the year, and the years are cached apart
    seeding = seeding_with({2027: np.array([0.0, 1.0])})
    assert seeding(2027, risk=np.array([1.0, 0.0]))[0] == pytest.approx(
        np.tile([1.0, 0.0], (3, 1)), abs=1e-6
    )
    assert seeding(2027)[0] == pytest.approx(probability)


def test_the_baseline_risk_is_the_mean_outbreak_size_of_each_county(tmp_path):
    for year in (2027, 2028, 2029, 2030):
        draws = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 5.0]]) + year
        save_samples(
            str(
                tmp_path
                / f"risk_projections_baseline_{year}_globals_prior_sd=10.npz"
            ),
            draws,
        )
    risk = baseline_risk_by_year(str(tmp_path), 10)
    assert sorted(risk) == [2027, 2028, 2029, 2030]
    assert risk[2029] == pytest.approx([2031.0, 2031.0, 2033.0])


def test_rho_of_the_years_after_2026_keeps_its_value_in_2026(monkeypatch):
    rho = {2011: 1.0, 2012: 2.0, 2013: 2.0, 2014: 3.0}
    imports = {2011: 10, 2012: 20, 2013: 10, 2014: 40}
    monkeypatch.setattr(
        future_seeding,
        "places_per_import_series",
        lambda data_dir, years: (rho, imports),
    )
    settings = {"rho_fit_years": [2012, 2013, 2014], "imports_year": 2014}
    seeding = make_future_seeding(
        np.full((5, 2), 0.5), np.ones((5, 2)), "data", settings, 1
    )
    line = trend_line(rho, [2012, 2013, 2014])
    assert seeding.rho_trend(2026) == pytest.approx(line(2026))
    assert seeding.rho_trend(2030) == pytest.approx(line(2026))
    assert seeding.rho_trend(2025) == pytest.approx(line(2025))
    # rho and the imports have the spread of their yearly changes
    assert seeding.rho_log_sd == pytest.approx(import_log_spread(rho))
    assert seeding.imports_log_sd == pytest.approx(import_log_spread(imports))
    assert seeding.imports_spread


def settings_of_the_toy_series(monkeypatch):
    rho = {2011: 1.0, 2012: 2.0, 2013: 2.0, 2014: 3.0}
    imports = {2011: 10, 2012: 20, 2013: 10, 2014: 40}
    monkeypatch.setattr(
        future_seeding,
        "places_per_import_series",
        lambda data_dir, years: (rho, imports),
    )
    return {"rho_fit_years": [2012, 2013, 2014], "imports_year": 2014}


def test_the_county_scoring_of_a_known_year_uses_the_importation_draws_as_they_are(
    monkeypatch,
):
    settings = settings_of_the_toy_series(monkeypatch)
    probability, counts = np.full((6, 3), 0.2), np.full((6, 3), 0.25)
    got = county_scoring_seeding(
        2014, probability, counts, "data", settings, 1
    )
    assert got[0] is probability and got[1] is counts


def test_the_county_scoring_of_a_later_year_is_the_seeding_of_that_year(
    monkeypatch,
):
    settings = settings_of_the_toy_series(monkeypatch)
    n_places = 400
    risk = np.random.default_rng(0).gamma(1.0, 5.0, n_places)
    probability = np.full((50, n_places), 0.01)
    counts = np.full((50, n_places), 0.01)
    got = county_scoring_seeding(
        2015, probability, counts, "data", settings, 1, risk=risk
    )
    seeding = make_future_seeding(probability, counts, "data", settings, 1)
    want = seeding(2015, risk=risk)
    assert got[0] == pytest.approx(want[0]) and got[1] == pytest.approx(
        want[1]
    )
    # the draws seed their own rho times their own imports (those below the
    # cap of the number of places), and the riskiest place is seeded more
    # often than the least risky one
    target = seeding.rho(2015) * seeding.imports_of(2015)
    below = target < 300
    assert below.sum() > 10
    assert got[0].sum(axis=1)[below] == pytest.approx(target[below], rel=1e-6)
    assert got[0][:, risk.argmax()].mean() > got[0][:, risk.argmin()].mean()


def test_the_county_worlds_share_their_imports_between_models_and_follow_the_probability():
    n = 20000
    counts = np.tile([0.5, 2.0], (n, 1))
    first = np.tile([0.1, 0.9], (n, 1))
    second = np.tile([0.6, 0.3], (n, 1))
    seeded_a, imports_a = county_worlds(first, counts, 1, 2026)
    seeded_b, imports_b = county_worlds(second, counts, 1, 2026)
    # the models of a year have the same imports whatever their probabilities
    assert np.array_equal(imports_a, imports_b)
    assert seeded_a.mean(axis=0) == pytest.approx([0.1, 0.9], abs=0.01)
    assert seeded_b.mean(axis=0) == pytest.approx([0.6, 0.3], abs=0.01)
    assert imports_a.mean(axis=0) == pytest.approx([0.5, 2.0], abs=0.03)
    # another year has other worlds
    assert not np.array_equal(
        imports_a, county_worlds(first, counts, 1, 2025)[1]
    )
