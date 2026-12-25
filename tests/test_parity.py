"""Verify full-row numerical parity between JSON results, REPORT.md, README.md, and figures."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_report_and_readme_full_parity() -> None:
    """Every table cell, conservation error, path count, and calibration artifact must match 100%."""
    script_path = Path("scripts/verify_report_parity.py")
    spec = importlib.util.spec_from_file_location("verify_report_parity", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    errors = mod.verify_parity()
    assert errors == [], "Report parity mismatches:\n" + "\n".join(errors)
