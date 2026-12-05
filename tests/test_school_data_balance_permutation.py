"""
The state-level permutation Mann-Whitney test of
analysis/table_school_data_balance_permutation.py on a toy dataset.

4 states: A = (1, 2), B = (3), C = (4, 5), D = (6); 'with' = A and B.
Ranks are 1..6, so U(with) = (1 + 2 + 3) - 3*4/2 = 0 and
z = (0 - 4.5) / sqrt(3*3/12 * 7) = -1.964. The 6 ways of picking 2 of the 4
states give |z| = 1.964 (AB, CD), 0.926 (AC, BD), 0.655 (AD, BC), so the
exact two-sided p = 2/6.
"""

import importlib.util
import os

import numpy as np
import pytest
from scipy import stats

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "analysis",
    "table_school_data_balance_permutation.py",
)
spec = importlib.util.spec_from_file_location("balance", SCRIPT)
balance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(balance)

VALUES = np.array([1, 2, 3, 4, 5, 6.0])
STATE = np.array(["A", "A", "B", "C", "C", "D"])
GROUP = np.array([True, True, True, False, False, False])


def test_u_and_z_by_hand():
    u, z, _, _ = balance.state_permutation_mwu(VALUES, GROUP, STATE, n_perm=10)
    assert u == 0
    assert z == pytest.approx(-4.5 / np.sqrt(9 / 12 * 7))


def test_states_never_split_and_p_matches_enumeration():
    _, _, p, z_null = balance.state_permutation_mwu(
        VALUES, GROUP, STATE, n_perm=20_000
    )
    # the only possible null |z| values are those of the 6 state allocations
    allowed = np.array(
        [
            4.5 / np.sqrt(9 / 12 * 7),
            2 / np.sqrt(8 / 12 * 7),
            1.5 / np.sqrt(9 / 12 * 7),
        ]
    )
    assert np.all(
        np.min(np.abs(np.abs(z_null)[:, None] - allowed), axis=1) < 1e-9
    )
    assert p == pytest.approx(1 / 3, abs=0.02)


def test_reproducible_with_seed():
    r1 = balance.state_permutation_mwu(
        VALUES, GROUP, STATE, n_perm=500, seed=1
    )
    r2 = balance.state_permutation_mwu(
        VALUES, GROUP, STATE, n_perm=500, seed=1
    )
    assert r1[2] == r2[2] and np.array_equal(r1[3], r2[3])


def test_tied_values_match_scipy():
    rng = np.random.default_rng(0)
    state = np.repeat(np.arange(8), [3, 5, 2, 4, 6, 1, 3, 4])
    group = np.isin(state, [0, 2, 3, 6])
    values = rng.integers(0, 4, len(state)).astype(float)  # many ties
    u, z, _, _ = balance.state_permutation_mwu(values, group, state, n_perm=10)
    ref = stats.mannwhitneyu(
        values[group],
        values[~group],
        method="asymptotic",
        use_continuity=False,
    )
    assert u == ref.statistic
    assert 2 * stats.norm.sf(abs(z)) == pytest.approx(ref.pvalue)


def test_label_varying_within_state_raises():
    with pytest.raises(AssertionError):
        balance.state_permutation_mwu(
            VALUES, np.array([True, False, True, False, False, False]), STATE
        )
