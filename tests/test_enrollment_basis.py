import polars as pl

from outbreak_size import school_vaccination as sv


def diagnostic(rows):
    return pl.DataFrame(
        rows,
        schema={
            "source": pl.String,
            "state": pl.String,
            "enrollment_basis": pl.String,
        },
        orient="row",
    )


def test_the_diagnostic_becomes_the_states_of_each_basis_in_each_source():
    result = diagnostic(
        [
            ("chen_bento", "AZ", "denominator"),
            ("chen_bento", "CO", "denominator"),
            ("chen_bento", "DC", "ambiguous"),
            ("chen_bento", "TX", "not_denominator"),
            ("washington_post", "IN", "not_denominator"),
        ]
    )
    assert sv.enrollment_basis_settings(result) == {
        "chen_bento": {
            "denominator": ["AZ", "CO"],
            "ambiguous": ["DC"],
            "not_denominator": ["TX"],
        },
        "washington_post": {"not_denominator": ["IN"]},
    }


def test_a_diagnostic_with_no_states_gives_no_settings():
    assert sv.enrollment_basis_settings(diagnostic([])) == {}


def test_a_state_that_changed_or_appeared_or_left_is_reported():
    previous = diagnostic(
        [
            ("chen_bento", "AZ", "denominator"),  # unchanged
            ("chen_bento", "DC", "ambiguous"),  # changes to denominator
            ("chen_bento", "TX", "not_denominator"),  # leaves the result
        ]
    )
    current = diagnostic(
        [
            ("chen_bento", "AZ", "denominator"),
            ("chen_bento", "DC", "denominator"),
            ("washington_post", "IN", "not_denominator"),  # appears
        ]
    )
    changed = sv.changed_enrollment_basis(previous, current)
    assert changed.rows() == [
        ("chen_bento", "DC", "ambiguous", "denominator"),
        ("chen_bento", "TX", "not_denominator", "unknown"),
        ("washington_post", "IN", "unknown", "not_denominator"),
    ]


def test_an_unchanged_diagnostic_reports_nothing():
    result = diagnostic([("chen_bento", "AZ", "denominator")])
    assert sv.changed_enrollment_basis(result, result).height == 0
