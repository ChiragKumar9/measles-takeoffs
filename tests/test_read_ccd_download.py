"""download_raw of analysis/read_ccd_enrollment.py: fetches the zips that are missing, unzips only the CSV and TXT files, and does not fetch a zip it already has."""

import importlib.util
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(__file__))
spec = importlib.util.spec_from_file_location(
    "read_ccd", os.path.join(ROOT, "analysis", "read_ccd_enrollment.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)


def test_download_raw_unzips_csv_and_txt_and_skips_existing(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    make_zip(source / "a.zip", {"a.csv": "x\n1\n", "a.sas7bdat": "binary"})
    make_zip(source / "b.zip", {"B.TXT": "1|2\n"})
    urls = [(source / "a.zip").as_uri(), (source / "b.zip").as_uri()]
    raw = tmp_path / "raw"
    module.download_raw(str(raw), urls)
    assert sorted(os.listdir(raw)) == [
        "B.TXT",
        "a.csv",
        "a.zip",
        "b.zip",
    ]  # the SAS file is not unzipped
    assert (raw / "a.csv").read_text() == "x\n1\n"
    # a zip that is already there is not fetched again: delete its source and run again
    (source / "a.zip").unlink()
    module.download_raw(str(raw), urls[:1])
    assert (raw / "a.csv").exists()
