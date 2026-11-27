import pytest

from outbreak_size.prior_sd import parse_sd


@pytest.mark.parametrize(
    "text, expected",
    [("1", 1), ("10", 10), ("10.0", 10), ("0.5", 0.5), ("2.50", 2.5)],
)
def test_the_sd_is_written_as_the_file_names_write_it(text, expected):
    sd = parse_sd(text)
    assert sd == expected
    # 10 and not 10.0: the name of a file carries `globals_prior_sd=10`
    assert f"globals_prior_sd={sd}" == f"globals_prior_sd={expected}"


@pytest.mark.parametrize("text", ["0", "-1", "abc", ""])
def test_a_sd_that_is_not_positive_or_not_a_number_is_refused(text):
    with pytest.raises(ValueError):
        parse_sd(text)
