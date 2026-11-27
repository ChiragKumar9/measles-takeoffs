import numpy as np
import pytest

from outbreak_size import future_seeding
from outbreak_size.future_seeding import (
    FutureSeeding,
    draw_seeding,
    import_log_spread,
    trend_line,
    validation_seeding,
    world_cases,
)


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


def seeding_of(
    p, e, rho, imports, spread=False, n_draws=3, seed=1, rho_floor=0.0
):
    probability = np.tile(np.array(p, dtype=float), (n_draws, 1))
    counts = np.tile(np.array(e, dtype=float), (n_draws, 1))
    return FutureSeeding(
        probability,
        counts,
        flat_line(rho),
        imports,
        0.5,
        rho_floor,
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
    # CHANGED on purpose (it asserted that a draw's level was the same in
    # every year): the level of a year is independent of the other years'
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
        np.full((50, 2), 0.5), np.ones((50, 2)), line, 8, 0.5, -100.0, 1
    )
    for year in (2027, 2030):
        assert seeding.rho(year) == pytest.approx(np.full(50, line(year)))


def test_rho_never_falls_below_the_floor():
    # a falling line, 2.0 at 2021 and 0.2 at 2023: in 2030 it is negative
    line = trend_line({2021: 2.0, 2022: 1.1, 2023: 0.2}, [2021, 2022, 2023])
    seeding = FutureSeeding(
        np.full((50, 2), 0.5), np.ones((50, 2)), line, 8, 0.5, 0.3, 1
    )
    assert (seeding.rho(2030) >= 0.3).all()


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
        0.0,
        1,
        imports_spread=False,
    )
    probability, _ = seeding(2027)
    assert probability.sum(axis=1) == pytest.approx([1.2, 1.2, 1.2], abs=1e-9)


def test_a_year_is_solved_once_whatever_the_order_of_the_years():
    seeding = imports_spread_seeding(n_draws=200)
    calls = []
    solve = seeding._c
    seeding._c = lambda year: calls.append(year) or solve(year)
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


def test_a_validation_year_uses_only_what_is_known_before_it(monkeypatch):
    rho = {2019: 1.0, 2020: 1.5, 2021: 2.5, 2022: 9.0}
    imports = {
        2012: 10,
        2013: 20,
        2014: 10,
        2015: 40,
        2019: 40,
        2020: 4000,
        2021: 40,
        2022: 50,
        2023: 12345,
    }
    seen = {}

    def places_per_import(data_dir, years):
        seen["years"] = years
        return rho, imports

    monkeypatch.setattr(
        future_seeding, "places_per_import_series", places_per_import
    )
    probability = np.full((4, 3), 0.2)
    counts = np.full((4, 3), 0.1)
    seeding = validation_seeding(
        probability, counts, "data", 2022, {"rho_floor": 0.5}, 1
    )
    # the years of rho are those before the year; rho is the mean of the three
    # years before it (2019-2021), the same in the whole year; the imports are
    # those of 2021 (the year before 2022), their spread that of the changes up
    # to 2021 (2022 and 2023 are not used)
    assert max(seen["years"]) == 2021
    assert seeding.rho(2022) == pytest.approx([(1.0 + 1.5 + 2.5) / 3] * 4)
    assert seeding.imports_level == 40
    known = {y: n for y, n in imports.items() if y <= 2021}
    assert seeding.imports_log_sd == pytest.approx(import_log_spread(known))
    assert seeding.imports_spread
