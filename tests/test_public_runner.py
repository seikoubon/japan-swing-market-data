import pytest

from japan_swing_market.runner import public_evidence


def test_public_evidence_only_emits_approved_fields():
    run = {
        "status": "probed", "end": "2026-11-24", "datasets_checked": 13, "pending_files": 0,
        "preflight_checks": {
            "quality": True, "data_signature_matches": True, "quality_sha_matches": True,
            "derived_stale": False, "incremental_pending": False,
        },
        "planned_files": [{"Key": "deliberately private test key"}],
        "error": "PRIVATE_ERROR_TEXT_SENTINEL",
    }
    assert public_evidence("incremental-probe", run) == {
        "status": "probed", "authenticated": True, "target_date_jst": "2026-11-24",
        "datasets_checked": 13, "previous_snapshot_verified": True,
        "catalog_changes_detected": False, "published_snapshot_verified": False,
    }
    run["preflight_checks"]["quality_sha_matches"] = False
    with pytest.raises(ValueError, match="Snapshot verification"):
        public_evidence("incremental-probe", run)


def test_publication_requires_r2_readback():
    run = {
        "status": "succeeded", "end": "2026-11-24", "datasets_checked": 13, "pending_files": 1,
        "preflight_checks": {"quality": False},
    }
    with pytest.raises(ValueError, match="Snapshot verification"):
        public_evidence("daily", run)
    run["published_snapshot"] = "passed"
    assert public_evidence("daily", run)["published_snapshot_verified"]


def test_operational_summary_filters_private_details():
    from japan_swing_market.meter import activity

    run = {
        "status": "succeeded", "end": "2026-11-24", "datasets_checked": 13, "pending_files": 1,
        "preflight_checks": {"quality": False}, "published_snapshot": "passed",
        "paper_status": "published", "reference_rebuild": "version", "reference_reused": False,
        "reference_months_checked": 12, "reference_months_reused": 0,
        "quality_profile": {"files_scanned": 12, "files_reused": 80, "names": ["sensitive"]},
        "paper_dataset": {"status": "published", "files": 53, "data_bytes": 12500, "rows": 92,
                          "copied_data_bytes": 0, "bytes_written": 250, "identifiers": "sensitive"},
    }
    safe = public_evidence("daily", run)
    assert safe["paper_status"] == "published" and safe["paper_files"] == 53
    assert safe["reference_rebuild"] == "version" and not safe["reference_reused"]
    assert safe["reference_months_checked"] == 12 and safe["quality_files_reused"] == 80
    assert "sensitive" not in str(safe) and "paper_data_bytes" not in safe and "paper_rows" not in safe
    detailed = activity(run, private=True)
    assert detailed["paper_data_bytes"] == 12500 and detailed["paper_copied_data_bytes"] == 0
    assert detailed["paper_rows"] == 92 and "sensitive" not in str(detailed)
    for changes in ({"paper_status": "sensitive"}, {"paper_status": "failed"},
                    {"reference_reused": "sensitive"}, {"reference_rebuild": "sensitive"},
                    {"reference_months_reused": -1}, {"reference_months_checked": True},
                    {"paper_dataset": {"status": "published", "files": "sensitive"}}):
        with pytest.raises(ValueError):
            public_evidence("daily", {**run, **changes})
