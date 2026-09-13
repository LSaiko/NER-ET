"""Tests for the ValiOOP ToolAdapter. Skipped entirely if valioop-core (the
optional 'valioop' extra) isn't installed — it's not a base dependency."""
import pytest

valioop_core = pytest.importorskip("valioop.core.contracts")

import app.valioop_adapter as adapter  # noqa: E402
from app.schemas import CanonicalEntity, EntityCounts, ResolvedEntities  # noqa: E402


def _raw_entities() -> list[dict]:
    return [
        {"label": "PERSON", "text": "Sarah Chen", "score": 0.98, "start": 0, "end": 10},
        {"label": "LOC", "text": "Boston", "score": 0.99, "start": 20, "end": 26},
    ]


def _resolved() -> ResolvedEntities:
    return ResolvedEntities(
        canonical_entities=[
            CanonicalEntity(label="PERSON", canonical_text="Sarah Chen",
                             variants=["Sarah Chen"], confidence=0.98),
        ],
        entity_counts=EntityCounts(PERSON=1, LOC=1),
        resolution_notes="No ambiguities found.",
    )


def test_missing_text_is_a_clean_error():
    result = adapter.get_adapter().run({})
    assert result.status is valioop_core.Status.ERROR
    assert "text" in result.error_message


def test_high_confidence_skips_resolver_and_emits_data_result(monkeypatch):
    monkeypatch.setattr(adapter, "extract_entities", lambda t: _raw_entities())
    monkeypatch.setattr(adapter, "resolve_entities",
                         lambda raw, text: (_ for _ in ()).throw(AssertionError("should not run")))
    result = adapter.get_adapter().run({"text": "Sarah Chen visited Boston."})
    assert result.status is valioop_core.Status.OK
    assert result.phase is valioop_core.Phase.ONE
    assert isinstance(result.payload, valioop_core.DataResult)
    assert result.payload.row_count == 2
    assert result.metadata["claude_invoked"] is False


def test_low_confidence_uses_resolved_canonical_entities(monkeypatch):
    low = _raw_entities()
    low[0]["score"] = 0.5
    monkeypatch.setattr(adapter, "extract_entities", lambda t: low)
    monkeypatch.setattr(adapter, "resolve_entities", lambda raw, text: _resolved())
    result = adapter.get_adapter().run({"text": "Sarah Chen visited Boston."})
    assert result.status is valioop_core.Status.OK
    assert result.payload.row_count == 1
    assert result.payload.records[0]["text"] == "Sarah Chen"
    assert result.metadata["claude_invoked"] is True


def test_resolver_failure_falls_back_with_warning(monkeypatch):
    low = _raw_entities()
    low[0]["score"] = 0.5
    monkeypatch.setattr(adapter, "extract_entities", lambda t: low)
    monkeypatch.setattr(adapter, "resolve_entities", lambda raw, text: None)
    result = adapter.get_adapter().run({"text": "Sarah Chen visited Boston."})
    assert result.status is valioop_core.Status.WARN
    assert result.payload.row_count == 2  # fell back to raw entities
    assert len(result.findings) == 1
