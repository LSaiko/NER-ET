"""ToolAdapter that plugs NER-ET into the ValiOOP tool ecosystem.

Discovered through the ``valioop.tools`` entry-point group (see
pyproject.toml), the way every other Phase tool in the portfolio is. Wraps
NER-ET's own extract -> resolve pipeline as a Phase ONE (data-producing)
ValiOOP tool: config supplies the document text, and the adapter returns a
ToolResult whose payload is a DataResult of canonicalized entity records —
the same contract castcsv and the other data tools use, so a real
valioop-core pipeline run picks NER-ET up and docforge renders it on
data-schema.html alongside them.

Only importable when the optional 'valioop' extra is installed
(pip install -e ".[valioop]") — valioop-core is not a dependency of the
FastAPI app itself, and this module is never imported by app.main.
"""
from __future__ import annotations

from typing import Any

from valioop.core.contracts import DataResult, Finding, Phase, Severity, Status, ToolResult

from app.main import should_invoke_claude
from app.ner_pipeline import extract_entities
from app.resolver import resolve_entities
from app.schemas import CanonicalEntity

_SCHEMA = {"label": "str", "text": "str", "confidence": "float", "variants": "list[str]"}


def _records_from_raw(raw: list[dict]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"label": e["label"], "text": e["text"], "confidence": e["score"], "variants": []}
        for e in raw
    )


def _records_from_resolved(canonical_entities: list[CanonicalEntity]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "label": c.label,
            "text": c.canonical_text,
            "confidence": c.confidence,
            "variants": list(c.variants),
        }
        for c in canonical_entities
    )


class NerEtAdapter:
    """Adapter exposing NER-ET's pipeline as a ValiOOP Phase ONE tool."""

    name = "ner-et"

    def run(self, config: dict[str, Any]) -> ToolResult:
        text = (config or {}).get("text")
        if not text:
            return ToolResult(
                tool=self.name,
                phase=Phase.ONE,
                status=Status.ERROR,
                error_message="config['text'] is required.",
            )

        try:
            raw = extract_entities(text)
        except Exception as exc:  # noqa: BLE001 — surfaced as a clean ERROR ToolResult
            return ToolResult(
                tool=self.name,
                phase=Phase.ONE,
                status=Status.ERROR,
                error_message=f"{type(exc).__name__}: {exc}",
            )

        claude_invoked = should_invoke_claude(raw)
        resolved = resolve_entities(raw, text) if claude_invoked else None

        findings: tuple[Finding, ...] = ()
        if claude_invoked and resolved is None:
            findings = (
                Finding(
                    severity=Severity.WARN,
                    message="Claude Resolver failed after retries; falling back to raw BERT/spaCy output.",
                    source=self.name,
                ),
            )

        records = (
            _records_from_resolved(resolved.canonical_entities) if resolved else _records_from_raw(raw)
        )
        payload = DataResult(
            records=records,
            schema=_SCHEMA,
            source=self.name,
            row_count=len(records),
            format="ner-entities",
        )

        return ToolResult(
            tool=self.name,
            phase=Phase.ONE,
            status=Status.WARN if findings else Status.OK,
            payload=payload,
            findings=findings,
            metadata={"claude_invoked": claude_invoked, "entity_count": len(raw)},
        )


def get_adapter() -> NerEtAdapter:
    """Entry-point factory returning a ready adapter instance."""
    return NerEtAdapter()
