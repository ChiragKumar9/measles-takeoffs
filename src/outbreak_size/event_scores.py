"""
The event-matched risk score: the places are ranked, for the outcome "at least k
cases", by the model's probability of that outcome. The expected cases (the
score of the other levels, and of the Spearman rho) rank a place by its mean,
which can put a place of a few likely cases above one that is likely to have
none and could have many; the probability of the outcome is the quantity that
the AUROC, the AUPRC and the flags of that level score. Levels 1+ and 0+ keep
the expected cases (the outcome of 1+ is an import, which the expected cases
already rank), so do the models without draws.

The probability of "at least k cases" of a place (k >= 2). The model's cases of
a draw are the imported cases plus, when there is an import, the outbreak that
follows (importation.total_case_draws): n + size when n >= 1 and none when
n = 0, with n Poisson with the expected imports of the draw (lambda) and one
outbreak size per place and draw. So the cases reach k when n >= 1 and
n + size >= k: with the outbreak of the draw `size`, when n is at least
max(k - size, 1). Two imports and an outbreak of k - 2 cases count, as do 10
imports and none. The probability of the draw is P(n >= max(k - size, 1)), the
Poisson tail of lambda, and the score of the place its mean over the draws.
- outbreak cases (the places that had a case; no imports): the mean over the
  draws of 1(size >= k).
The mechanistic model's outbreak size is Poisson with the mean mu of the place,
independent of the draws, so its probability is the mean over the draws of
P(n >= k) + sum over n = 1..k-1 of P(n) P(size >= k - n), where the mean over
the draws of the Poisson probabilities P(n) and tails P(n >= k) depends only on
the importation draws of the year (import_count_moments, once for all the
models of a year). Its outbreak-case probability rises with its mean (the same
ranking as the expected cases, which it keeps).

Places with the same probability are ranked by the expected cases, so a place
has a score of its own for every level whatever the draws (a probability of 0
is common at the high levels). The score is the rank of the place (higher is
higher risk); only its order is used.
"""

import numpy as np
from scipy.special import gammaln, pdtrc
from scipy.stats import rankdata

from outbreak_size.county_scores import OUTCOME_LEVELS, LevelScores

# the levels that have a score of their own
EVENT_LEVELS = tuple(level for level in OUTCOME_LEVELS if level >= 2)
# the draws are processed in blocks of this many, to bound the memory
BLOCK = 500


def ranked_by(score, base):
    """The rank of each place by `score`, places with the same score ranked by
    `base` (higher is higher), places the same in both sharing a rank."""
    score, base = np.asarray(score, dtype=float), np.asarray(base, dtype=float)
    key = rankdata(score, method="min") * (len(score) + 1) + rankdata(
        base, method="min"
    )
    return rankdata(key, method="min").astype(float)


def probability_of_level(outbreak_size, expected_imports, level):
    """
    The probability, in each draw and place, that the cases including imports
    reach `level`: P(n >= max(level - size, 1)) for n Poisson with the
    expected imports (the module's rule). The arrays are [n_draws, n_places]
    (or any equal shapes); an outbreak size that is not a whole number is
    rounded up (the cases are whole numbers).
    """
    size = np.ceil(np.asarray(outbreak_size, dtype=np.float64))
    lam = np.asarray(expected_imports, dtype=np.float64)
    assert size.shape == lam.shape, (size.shape, lam.shape)
    needed = np.maximum(level - size, 1)
    return pdtrc(needed - 1, lam)


def statistical_outbreak_event_score(
    outbreak_size_draws, expected_outbreak, level
):
    """
    The event-matched score of the outbreak cases (the places that had a case)
    of a model with draws at one level: the rank of the places by the share of
    the draws with an outbreak of `level` cases or more, ties by the expected
    outbreak size. outbreak_size_draws: [n_draws, n_places];
    expected_outbreak: [n_places].
    """
    return ranked_by(
        np.mean(
            np.asarray(outbreak_size_draws) >= level, axis=0, dtype=np.float64
        ),
        expected_outbreak,
    )


def statistical_event_scores(
    outbreak_size_draws,
    expected_imports,
    expected_cases,
    expected_outbreak,
    levels=EVENT_LEVELS,
):
    """
    The event-matched scores of a model with draws, as (cases including
    imports, outbreak cases): two LevelScores of every place.

    outbreak_size_draws, expected_imports: [n_draws, n_places] (the outbreak
    size of each draw and the expected imports of the same draw);
    expected_cases, expected_outbreak: [n_places] the expected cases (the
    mean of the draws, the score of the levels without their own and the
    tie-break) of the cases including imports and of the outbreak cases.
    """
    size = np.asarray(outbreak_size_draws)
    lam = np.asarray(expected_imports)
    assert size.shape == lam.shape, (size.shape, lam.shape)
    cases, outbreak = {}, {}
    for level in levels:
        total = np.zeros(size.shape[1])
        for start in range(0, size.shape[0], BLOCK):
            block = slice(start, start + BLOCK)
            total += probability_of_level(size[block], lam[block], level).sum(
                axis=0
            )
        cases[level] = ranked_by(total / size.shape[0], expected_cases)
        outbreak[level] = statistical_outbreak_event_score(
            size, expected_outbreak, level
        )
    return (
        LevelScores(expected_cases, cases),
        LevelScores(expected_outbreak, outbreak),
    )


def import_count_moments(expected_imports, levels=EVENT_LEVELS):
    """
    What the mechanistic model's probability of a level needs of the
    importation draws of a year: for n = 1..max(levels) - 1, the mean over the
    draws of the Poisson probability of n imports ("pmf", row n), and for each
    level k the mean over the draws of the probability of k imports or more
    ("tail", {k: [n_places]}). expected_imports: [n_draws, n_places].
    """
    lam = np.asarray(expected_imports)
    n_draws, n_places = lam.shape
    top = max(levels) - 1
    pmf = np.zeros((top + 1, n_places))
    tail = {level: np.zeros(n_places) for level in levels}
    for start in range(0, n_draws, BLOCK):
        block = np.asarray(lam[start : start + BLOCK], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_lam = np.log(block)
            for n in range(1, top + 1):
                # exp(n log(lam) - lam - log(n!)), 0 where lam is 0
                term = np.exp(n * log_lam - block - gammaln(n + 1))
                pmf[n] += np.where(block > 0, term, 0.0).sum(axis=0)
        for level in levels:
            tail[level] += pdtrc(level - 1, block).sum(axis=0)
    return {
        "pmf": pmf / n_draws,
        "tail": {level: value / n_draws for level, value in tail.items()},
    }


def mechanistic_event_scores(
    mean_outbreak_size, moments, expected_cases, levels=EVENT_LEVELS
):
    """
    The event-matched score of the cases including imports of the mechanistic
    model, a LevelScores of every place (the outbreak cases keep the expected
    cases, see the module).

    mean_outbreak_size: [n_places] the mean of the Poisson outbreak size (the
    mean limited to the population); moments: import_count_moments of the
    importation draws of the year; expected_cases: [n_places].
    """
    mu = np.asarray(mean_outbreak_size, dtype=np.float64)
    scores = {}
    for level in levels:
        probability = moments["tail"][level].copy()
        for n in range(1, level):
            probability += moments["pmf"][n] * pdtrc(level - n - 1, mu)
        scores[level] = ranked_by(probability, expected_cases)
    return LevelScores(expected_cases, scores)
