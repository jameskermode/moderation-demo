import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def _run(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "moderation.cli", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def test_cli_mean_std_end_to_end(tmp_path):
    out_csv = tmp_path / "moderated.csv"
    plots = tmp_path / "plots"
    r = _run(
        str(FIXTURES / "moodle_sample.csv"),
        "--target-mean", "55",
        "--target-std", "12",
        "--output", str(out_csv),
        "--plots-dir", str(plots),
    )
    assert r.returncode == 0, r.stderr
    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert "Moderated" in df.columns
    # The "-" row stays NaN after moderation
    assert df["Moderated"].isna().sum() == 1
    # Endpoints fixed: Gita (0.0) -> 0.0, Hank (100.0) -> 100.0
    assert df.loc[df["First name"] == "Gita", "Moderated"].iloc[0] == 0.0
    assert df.loc[df["First name"] == "Hank", "Moderated"].iloc[0] == 100.0
    # Plots exist
    assert (plots / "qq.png").exists()
    assert (plots / "hist.png").exists()


def test_cli_cdf_target(tmp_path):
    out_csv = tmp_path / "moderated.csv"
    r = _run(
        str(FIXTURES / "moodle_sample.csv"),
        "--target-sample", str(FIXTURES / "prior_cohort.csv"),
        "--target-column", "Grade",
        "--output", str(out_csv),
    )
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out_csv)
    assert "Moderated" in df.columns


def test_cli_missing_column_fails_loudly(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Name,Score\nAlice,50\n")
    r = _run(
        str(bad),
        "--target-mean", "55",
        "--target-std", "12",
        "--output", str(tmp_path / "out.csv"),
    )
    assert r.returncode != 0
    assert "Course total" in r.stderr


def test_cli_requires_a_target_mode(tmp_path):
    r = _run(
        str(FIXTURES / "moodle_sample.csv"),
        "--output", str(tmp_path / "out.csv"),
    )
    assert r.returncode != 0


def test_cli_no_fix_endpoints(tmp_path):
    out_csv = tmp_path / "moderated.csv"
    r = _run(
        str(FIXTURES / "moodle_sample.csv"),
        "--target-mean", "55",
        "--target-std", "12",
        "--no-fix-endpoints",
        "--output", str(out_csv),
    )
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out_csv)
    # Without anchoring, 0.0 does not get mapped to 0.0 in general
    gita = df.loc[df["First name"] == "Gita", "Moderated"].iloc[0]
    assert gita != 0.0
