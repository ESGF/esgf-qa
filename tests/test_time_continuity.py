"""Regressions for CMIP7 climatology and subhourly inter-file continuity."""

import json

import pytest
from netCDF4 import Dataset

from esgf_qa.con_checks import continuity_checks


def make_file(
    tmp_path,
    name,
    times,
    *,
    frequency="subhr",
    climatology=False,
    time_name="time",
    units="seconds since 2000-01-01",
    calendar="standard",
    bounds=None,
):
    path = tmp_path / f"{name}.nc"
    attrs = {"standard_name": "time", "axis": "T"}
    if climatology:
        attrs["climatology"] = "climatology_bnds"
    with Dataset(path, "w") as dataset:
        dataset.createDimension(time_name, len(times))
        time = dataset.createVariable(time_name, "f8", (time_name,))
        time[:] = times
        time.units = units
        time.calendar = calendar
        time.setncatts(attrs)
    summary = path.with_suffix(".json")
    summary.write_text(
        json.dumps(
            {
                "variable_attributes": {time_name: attrs},
                "time_info": {
                    "time0": times[0],
                    "timen": times[-1],
                    "bound0": bounds[0] if bounds else None,
                    "boundn": bounds[1] if bounds else None,
                    "units": units,
                    "calendar": calendar,
                    "frequency": frequency,
                },
            }
        )
    )
    return str(path), {"consistency_file": str(summary)}


def messages(*files):
    details = dict(files)
    return continuity_checks("dataset", {"dataset": list(details)}, details, {})[
        "Time continuity"
    ]["msgs"]


@pytest.mark.parametrize("step", [60, 600, 900, 1800])
@pytest.mark.parametrize("frequency", ["subhr", "subhrPt"])
def test_regular_subhourly_series_accepts_actual_step(tmp_path, step, frequency):
    first = make_file(tmp_path, "a", [0, step], frequency=frequency)
    second = make_file(tmp_path, "b", [2 * step, 3 * step], frequency=frequency)
    assert not messages(first, second)


@pytest.mark.parametrize("boundary", [1800, 3600, 7200])
def test_subhourly_missing_duplicate_or_overlapping_sample_is_reported(
    tmp_path, boundary
):
    first = make_file(tmp_path, "a", [0, 1800, 3600])
    second = make_file(tmp_path, "b", [boundary, boundary + 1800])
    assert any("Gap in time axis" in msg for msg in messages(first, second))


def test_changed_subhourly_cadence_is_reported(tmp_path):
    first = make_file(tmp_path, "a", [0, 600])
    second = make_file(tmp_path, "b", [1200, 3000])
    assert any(
        "Inconsistent subhourly time steps" in msg for msg in messages(first, second)
    )


def test_unreadable_subhourly_file_does_not_silently_pass(tmp_path):
    first = make_file(tmp_path, "a", [0, 1800])
    second = make_file(tmp_path, "b", [3600, 5400])
    (tmp_path / "a.nc").unlink()
    assert any("could not be verified" in msg for msg in messages(first, second))


def test_subhourly_singleton_does_not_guess_cadence(tmp_path):
    first = make_file(tmp_path, "a", [0])
    second = make_file(tmp_path, "b", [1800, 3600])
    assert any("could not be verified" in msg for msg in messages(first, second))


def test_subhourly_supports_different_units_calendar_and_time_name(tmp_path):
    first = make_file(tmp_path, "a", [0, 1800], calendar="360_day", time_name="t")
    second = make_file(
        tmp_path,
        "b",
        [1, 1.5],
        calendar="360_day",
        time_name="t",
        units="hours since 2000-01-01",
    )
    assert not messages(first, second)


def test_subhourly_still_checks_bounds(tmp_path):
    first = make_file(tmp_path, "a", [0, 1800], bounds=[-900, 2700])
    second = make_file(tmp_path, "b", [3600, 5400], bounds=[2800, 6300])
    found = messages(first, second)
    assert not any("Gap in time axis" in msg for msg in found)
    assert any("Gap in time bounds" in msg for msg in found)


def test_climatology_representative_dates_are_not_tested_as_monthly_series(tmp_path):
    first = make_file(tmp_path, "a", [100, 434], frequency="mon", climatology=True)
    second = make_file(tmp_path, "b", [32000, 32334], frequency="mon", climatology=True)
    assert not messages(first, second)


def test_climatology_breaks_the_comparison_chain(tmp_path):
    first = make_file(tmp_path, "a", [0, 86400], frequency="day")
    climate = make_file(tmp_path, "b", [100, 434], frequency="mon", climatology=True)
    last = make_file(tmp_path, "c", [1000000, 1086400], frequency="day")
    assert not messages(first, climate, last)


def test_normal_files_after_climatology_still_detect_real_gap(tmp_path):
    climate = make_file(tmp_path, "a", [100, 434], frequency="mon", climatology=True)
    first = make_file(tmp_path, "b", [0, 86400], frequency="day")
    last = make_file(tmp_path, "c", [259200, 345600], frequency="day")
    assert any("Gap in time axis" in msg for msg in messages(climate, first, last))


def test_ordinary_monthly_gap_is_still_reported(tmp_path):
    first = make_file(
        tmp_path, "a", [15, 45], frequency="mon", units="days since 2000-01-01"
    )
    second = make_file(
        tmp_path, "b", [120, 151], frequency="mon", units="days since 2000-01-01"
    )
    assert any("Gap in time axis" in msg for msg in messages(first, second))
