"""
What is known about the school sources, state by state.

These are facts about the files (found by looking at them, or measured), not
settings of the analysis, so they live here and not in params.yml. Each state
has the reason it is listed. analysis/assemble_school_vaccination.py adds them
to the settings of params.yml (school_vaccination) under the keys that
school_vaccination.py reads.
"""

# The Chen & Bento "school" file of these states holds school districts, not
# schools. The other Chen & Bento states are schools (the release's level
# column says "school", and its school counts match the Washington Post's).
CHEN_BENTO_DISTRICT_STATES = {
    "TX": (
        "about 1,730 rows a year (a school count would be about 9,000), and in "
        "106 of 108 comparable counties its rates equal the Washington Post "
        "district rows"
    ),
}

# Grade scope, reviewed by hand. The Washington Post names of these states
# include high, middle and intermediate schools.
SECONDARY_INCLUDED_STATES = {
    state: "its Washington Post names include high, middle and intermediate schools"
    for state in ["IA", "HI", "VT", "NY"]
}

# Grade scope, reviewed by hand. The enrollment of these states is that of all
# grades (a school's enrollment is not the kindergarten class).
ALL_GRADE_ENROLLMENT_STATES = {
    state: "its enrollment is that of all grades" for state in ["IL", "IA"]
}

# Why wapo_min_share_of_chen_bento (params.yml) is 0.9. The Washington Post
# year of a state is used only if the file has at least that share of the rated
# schools Chen & Bento has there: a partial file does not replace a complete
# one. The states below are under it (the share of Chen & Bento's schools);
# every other state is at 91% or more. This is documentation only: the pipeline
# computes the source of each state and school year itself
# (outputs/school_vaccination/source_by_state_year.csv).
WASHINGTON_POST_PARTIAL_FILES = {
    "IL": 0.55,
    "MN": 0.64,
    "IA": 0.83,
    "LA": 0.88,
}


def settings():
    """The facts as the settings that school_vaccination.py reads: the lists of
    states (the reasons stay here). The enrollment basis of each state is not
    among them: assemble_school_vaccination.py measures it from the data."""
    return {
        "chen_bento_district_states": list(CHEN_BENTO_DISTRICT_STATES),
        "secondary_included_states": list(SECONDARY_INCLUDED_STATES),
        "all_grade_enrollment_states": list(ALL_GRADE_ENROLLMENT_STATES),
    }
