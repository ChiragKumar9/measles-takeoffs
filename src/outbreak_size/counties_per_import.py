"""
Counties with cases per international import: how many places (counties, and
the regions and health districts the case data report as one place) had a case
in a year for each international import of the year. The importation model
(analysis/08_importation_model.py) seeds about 0.9 places per import; the ratio
of the data was about 1 in 2011-2024 and about 1.9 in 2025.

The imports are the state-level totals that script 08 uses
(import_data.clean_state_year_imports), not the imports of the analysis dataset
(which are the imports of the counties with a known import). The places with
cases are those of all the case records, not only those of the analysis dataset
(which holds the counties with vaccine data): a place is a county or a region
with at least one case in the year.
"""

import os

import numpy as np
import polars as pl

from outbreak_size import import_data


def count_places_with_cases(records):
    """
    The places with at least one case in each year, {year: number of places}.

    `records` has the columns state, county, year and cases, one row per place
    and year with cases (a region is one row: one place). A row without cases
    or without a county name (a state-level record) is not a place, and a place
    in two rows of a year is counted once.
    """
    places = (
        records.filter((pl.col("cases") > 0) & pl.col("county").is_not_null())
        .group_by("year")
        .agg(n=pl.struct("state", "county").n_unique())
    )
    return {int(year): int(n) for year, n in places.iter_rows()}


def counties_per_import(places_by_year, imports_by_year, years):
    """The places with cases of each year divided by its imports,
    {year: ratio}. A year without imports has no ratio and is an error."""
    assert all(imports_by_year[year] > 0 for year in years), (
        "a year without imports has no places per import"
    )
    return {
        year: places_by_year[year] / imports_by_year[year] for year in years
    }


def straight_line_trend(values_by_year, fit_years, target_year):
    """The value of the least-squares straight line through the values of
    `fit_years` at `target_year`."""
    slope, intercept = np.polyfit(
        fit_years, [values_by_year[year] for year in fit_years], 1
    )
    return float(slope * target_year + intercept)


def read_case_records(data_dir):
    """
    The case records of all the years, one row per place and year with cases:
    state, county, year and cases, from the outbreak spreadsheet and the 2025
    sheet (import_data.clean_case_records). South Carolina's 2025 records are
    left out, as they are of the imports: 2025 is a missing year for the state
    (outbreak_size.importation.STATES_WITHOUT_2025_IMPORTS), so its places with
    cases would have no imports to be divided by.
    """
    outbreaks = pl.read_excel(
        os.path.join(data_dir, "Combined Measles Dataset QCed.xlsx")
    ).rename(lambda column: column.lower())
    sheet_2025 = pl.read_csv(
        os.path.join(data_dir, "2025CasesImports QCed clean.csv"),
        schema_overrides={"fips": pl.String},
    )
    _, sheet_2025 = import_data.clean_case_records(outbreaks, sheet_2025)
    columns = ["state", "county", "year", "cases"]
    return pl.concat(
        [outbreaks.select(columns), sheet_2025.select(columns)],
        how="diagonal_relaxed",
    )


def read_state_year_imports(data_dir):
    """The imports of each state and year (state, year, imports): the totals
    of script 08."""
    outbreaks = pl.read_excel(
        os.path.join(data_dir, "Combined Measles Dataset QCed.xlsx")
    ).rename(lambda column: column.lower())
    sheet_2025 = pl.read_csv(
        os.path.join(data_dir, "2025CasesImports QCed clean.csv"),
        schema_overrides={"fips": pl.String},
    )
    _, sheet_2025 = import_data.clean_case_records(outbreaks, sheet_2025)
    return (
        import_data.clean_state_year_imports(
            pl.read_excel(
                os.path.join(data_dir, "IndigenousImportedFullData.xlsx")
            ),
            sheet_2025,
        )
        .group_by("state", "year")
        .agg(imports=pl.col("imported").sum())
    )
