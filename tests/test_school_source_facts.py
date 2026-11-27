import yaml

from outbreak_size import school_source_facts as facts


def test_the_settings_are_the_lists_of_states_that_school_vaccination_reads():
    settings = facts.settings()
    assert set(settings) == {
        "chen_bento_district_states",
        "secondary_included_states",
        "all_grade_enrollment_states",
    }
    # the lists of states keep the order the facts were written in
    assert settings["chen_bento_district_states"] == ["TX"]
    assert settings["secondary_included_states"] == ["IA", "HI", "VT", "NY"]
    assert settings["all_grade_enrollment_states"] == ["IL", "IA"]


def test_every_state_has_a_two_letter_code_and_a_reason():
    for table in [
        facts.CHEN_BENTO_DISTRICT_STATES,
        facts.SECONDARY_INCLUDED_STATES,
        facts.ALL_GRADE_ENROLLMENT_STATES,
    ]:
        for state, reason in table.items():
            assert len(state) == 2 and state.isupper(), state
            assert reason.strip(), f"{state} has no reason"


def test_the_partial_washington_post_files_are_under_the_threshold_of_params():
    with open("params.yml") as f:
        threshold = yaml.safe_load(f)["school_vaccination"][
            "wapo_min_share_of_chen_bento"
        ]
    assert all(
        share < threshold
        for share in facts.WASHINGTON_POST_PARTIAL_FILES.values()
    )
