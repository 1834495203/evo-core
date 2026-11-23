"""Tests for verification gating (disabled by default) and strict checks_passed enforcement when enabled."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evo_core.config import CoreConfig
from evo_core.system.research.evidence_contract import delivery_issues


def _snapshot(checks, *, outcome="supported", records=()):
    return {
        "study": {"scientific_outcome": outcome},
        "jobs": [
            {
                "id": "exp_1",
                "status": "succeeded",
                "spec": {"name": "baseline"},
                "checks": checks,
            }
        ],
        "records": list(records),
    }


def test_require_verification_defaults_to_false():
    cfg = CoreConfig()
    assert cfg.plugins.harness.require_verification is False
    snap = _snapshot(checks=[])
    assert delivery_issues(snap, "Report cites exp_1.") == []


def test_require_verification_enforces_checks_passed_not_just_nonempty_checks():
    unchecked = _snapshot(checks=[])
    issues_unchecked = delivery_issues(unchecked, "Report cites exp_1.", require_verification=True)
    assert issues_unchecked and "verify_experiment" in issues_unchecked[0]

    failed_check = _snapshot(checks=[{"name": "sanity", "passed": False}], outcome="supported")
    issues_failed = delivery_issues(failed_check, "Report cites exp_1.", require_verification=True)
    assert issues_failed and "checks_passed=False" in issues_failed[0]

    documented_refuted = _snapshot(
        checks=[{"name": "sanity", "passed": False}],
        outcome="refuted",
        records=[{"kind": "experiment", "refs": ["exp_1"], "text": "exp_1 failed sanity check"}],
    )
    assert delivery_issues(documented_refuted, "Report cites exp_1.", require_verification=True) == []

    passed_check = _snapshot(checks=[{"name": "sanity", "passed": True}], outcome="supported")
    assert delivery_issues(passed_check, "Report cites exp_1.", require_verification=True) == []
