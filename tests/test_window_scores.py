import numpy as np

from outbreak_size.window_scores import capture_curve


def test_capture_curve_leaves_out_a_tie_that_crosses_the_cutoff():
    # scores 3, 3, 1 and cases 6, 0, 3: the first two places tie, so the top 1 place
    # captures nothing (the block does not fit), the top 2 places 6 and all three 9
    curve = capture_curve(np.array([3.0, 3, 1]), np.array([6.0, 0, 3]))
    assert list(curve[:3]) == [0.0, 6.0, 9.0]


def test_cases_captured_ranks_by_mean_cases_not_by_the_probability_of_10_cases():
    from outbreak_size.county_scores import LevelScores
    from outbreak_size.summary_scores import YearPlaces
    from outbreak_size.window_scores import (
        CAPTURE_LEVEL,
        capture_column,
        captured_summary,
    )

    # 10 places, 20 cases in the first three. The mean cases rank the places
    # 1, 0, 2 (6 + 10 = 16 of the 20 cases in the top 2 = 80%); the probability of
    # 10+ cases ranks them 2, 0, 1 (4 + 10 = 14 of the 20 = 70%)
    truth = np.array([10.0, 6, 4, 0, 0, 0, 0, 0, 0, 0])
    mean_cases = np.array([8.0, 9, 7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    p_10 = np.array([0.5, 0.1, 0.9, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    scores = LevelScores(mean_cases, {CAPTURE_LEVEL: p_10})
    # the classification score is still the probability of 10+ cases
    assert list(scores.at(CAPTURE_LEVEL)[:3]) == [0.5, 0.1, 0.9]
    places = YearPlaces(truth, scores, np.arange(10), None, None, None)
    result = captured_summary(
        {2022: places}, {"W": [2022]}, 0, seed=1, replicates=5
    )
    column = capture_column(share=0.2)
    assert result["2022"][column][0] == 80.0
    assert result["W mean"][column][0] == 80.0
