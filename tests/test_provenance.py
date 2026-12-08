"""Provenance: the record that makes a number reproducible.

No GPU, no models, no network. Everything here runs against the local checkout
and a temporary directory.
"""

import json
import random
import subprocess

import numpy as np
import pytest

from polyphage import (
    TRACKED_PACKAGES,
    UPSTREAM_COMMITS,
    environment_report,
    format_environment,
    log_run,
    requirements_lines,
    set_global_seed,
    upstream_drift,
    write_environment,
    write_requirements,
)
from polyphage.validate import VariantReport


def test_global_seed_makes_both_generators_repeat():
    set_global_seed(99)
    a = (random.random(), float(np.random.rand()))
    set_global_seed(99)
    b = (random.random(), float(np.random.rand()))
    assert a == b


def test_different_seeds_differ():
    set_global_seed(1)
    a = float(np.random.rand())
    set_global_seed(2)
    b = float(np.random.rand())
    assert a != b


def test_environment_report_has_the_fields_a_result_needs():
    rep = environment_report()
    assert rep["python"]
    assert set(rep["packages"]) == set(TRACKED_PACKAGES)
    # numpy is a hard dependency, so it must resolve to a real version.
    assert rep["packages"]["numpy"]
    assert "cuda" in rep["accelerator"]
    assert rep["upstream_expected"] == UPSTREAM_COMMITS


def test_sha_is_read_from_the_checkout_not_assumed():
    rep = environment_report(code_repo=".")
    expected = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    if expected.returncode == 0:
        assert rep["polyphage_sha"] == expected.stdout.strip()


def test_missing_git_checkout_gives_none_rather_than_raising(tmp_path):
    # A gap in the record must not take the run down with it.
    rep = environment_report(code_repo=tmp_path)
    assert rep["polyphage_sha"] is None


def test_upstream_drift_is_silent_when_the_pin_holds():
    rep = {
        "upstream_expected": {"ProteinMPNN": "a" * 40},
        "upstream_actual": {"ProteinMPNN": "a" * 40},
    }
    assert upstream_drift(rep) == {}


def test_upstream_drift_names_the_repo_that_moved():
    rep = {
        "upstream_expected": {"ProteinMPNN": "a" * 40, "ThermoMPNN": "b" * 40},
        "upstream_actual": {"ProteinMPNN": "c" * 40, "ThermoMPNN": "b" * 40},
    }
    drift = upstream_drift(rep)
    assert list(drift) == ["ProteinMPNN"]
    assert drift["ProteinMPNN"] == ("a" * 40, "c" * 40)


def test_drift_unknown_when_the_clone_was_not_recorded():
    # No actual SHA is not the same as a matching SHA; neither is it drift.
    rep = {"upstream_expected": {"ProteinMPNN": "a" * 40}, "upstream_actual": {}}
    assert upstream_drift(rep) == {}


def test_requirements_skip_torch_and_anything_absent():
    rep = {"packages": {"numpy": "1.26.4", "torch": "2.3.0", "pymoo": None}}
    lines = requirements_lines(rep)
    assert lines == ["numpy==1.26.4"]


def test_written_requirements_can_be_read_back(tmp_path):
    rep = {"packages": {"numpy": "1.26.4", "pymoo": "0.6.1", "torch": "2.3.0"}}
    path = tmp_path / "requirements-colab.txt"
    write_requirements(rep, path)
    body = [
        l for l in path.read_text().splitlines() if l and not l.startswith("#")
    ]
    assert body == ["numpy==1.26.4", "pymoo==0.6.1"]


def test_write_environment_creates_the_directory(tmp_path):
    out = tmp_path / "results" / "environment.json"
    rep = write_environment(out)
    assert out.exists()
    assert json.loads(out.read_text())["python"] == rep["python"]


def test_format_environment_reports_drift_in_words():
    rep = environment_report()
    rep["upstream_actual"] = {"ProteinMPNN": "f" * 40}
    text = format_environment(rep)
    assert "DRIFT" in text
    assert "ProteinMPNN" in text


def test_format_environment_says_so_when_pins_hold():
    rep = environment_report()
    rep["upstream_actual"] = {"ProteinMPNN": UPSTREAM_COMMITS["ProteinMPNN"]}
    assert "matches the pinned commits" in format_environment(rep)


def _report(mut="A1B"):
    return VariantReport(
        sequence="ACDE",
        mutation_str=mut,
        n_mutations=1,
        objectives={"foldability": 1.0},
        hotspot_positions=[],
        exact_matches=[],
    )


def test_log_run_carries_provenance_into_the_record(tmp_path):
    path = tmp_path / "runs.jsonl"
    prov = environment_report()
    rec = log_run({"seed": 1}, [_report()], 12.3, path=path, provenance=prov)
    assert rec["provenance"]["python"] == prov["python"]
    stored = json.loads(path.read_text().strip())
    assert stored["provenance"]["packages"]["numpy"]


def test_log_run_without_provenance_still_works(tmp_path):
    # Older call sites must keep working; the field is explicitly null, so a
    # record with no provenance is distinguishable from one never written.
    path = tmp_path / "runs.jsonl"
    rec = log_run({"seed": 1}, [_report()], 1.0, path=path)
    assert rec["provenance"] is None
