# NER-ET

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688)
![HuggingFace](https://img.shields.io/badge/HuggingFace-bert--base--NER-yellow)
![Claude API](https://img.shields.io/badge/Claude-Resolver-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)

Extract named entities (PERSON, ORG, LOC, DATE) from any document via REST API.
BERT classifies — Claude resolves.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      NER-ET Pipeline                     │
│                                                         │
│  POST /extract                                          │
│       │                                                 │
│       ▼                                                 │
│  ┌──────────────────────┐                              │
│  │  dslim/bert-base-NER │  ──── PERSON, ORG, LOC       │
│  │  (token classifier)  │                              │
│  └──────────────────────┘                              │
│       │                                                 │
│  ┌────────────────┐                                     │
│  │  spaCy         │  ──── DATE entities                 │
│  │  en_core_web_sm│                                     │
│  └────────────────┘                                     │
│       │                                                 │
│       ▼   [if score<0.80 OR variants OR count>10]        │
│  ┌──────────────────────┐                              │
│  │  Claude Resolver     │  ──── Deduplicate + Summarize │
│  │  (Synthesizer role)  │                              │
│  └──────────────────────┘                              │
│       │                                                 │
│       ▼                                                 │
│  NERResponse JSON                                       │
└─────────────────────────────────────────────────────────┘
```

## Quickstart

```bash
git clone https://github.com/LSaiko/NER-ET
cd NER-ET
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env          # add your ANTHROPIC_API_KEY
uvicorn app.main:app --reload
# → http://localhost:8000/docs
```

## Example Request / Response

Request:

```json
POST /extract
{
  "text": "Dr. Sarah Chen signed off on the Medcore IQ protocol in Boston on March 4, 2024."
}
```

Response (abbreviated):

```json
{
  "entities": [
    { "label": "PERSON", "text": "Sarah Chen", "score": 0.98, "start": 4, "end": 14 },
    { "label": "ORG",    "text": "Medcore",    "score": 0.91, "start": 38, "end": 45 },
    { "label": "LOC",    "text": "Boston",     "score": 0.99, "start": 63, "end": 69 },
    { "label": "DATE",   "text": "March 4, 2024", "score": 1.0, "start": 73, "end": 87 }
  ],
  "resolved": {
    "canonical_entities": [
      { "label": "PERSON", "canonical_text": "Dr. Sarah Chen",
        "variants": ["Sarah Chen"], "confidence": 0.98 }
    ],
    "entity_counts": { "PERSON": 1, "ORG": 1, "LOC": 1, "DATE": 1 },
    "resolution_notes": "Dr. title form promoted as canonical. No ambiguities found."
  },
  "claude_invoked": true,
  "model": "dslim/bert-base-NER",
  "char_count": 88,
  "entity_count": 4
}
```

## Worked Example — Medical Document

A synthetic (non-real) medical device validation excerpt, chosen to exercise
dedup and the AMBIGUOUS/LOW confidence bands rather than just happy-path
extraction:

Request:

```json
POST /extract
{
  "text": "Protocol MC-204 was reviewed by Dr. Elena Vasquez on behalf of Northbridge Diagnostics. The verification testing was completed at the Denver facility on 11 March 2025. E. Vasquez signed the final validation report, which was countersigned by Vasquez's colleague J. Okafor on March 14, 2025."
}
```

Raw entities (abbreviated) — note the three surface forms for the same
person, and one low-confidence span from BERT's WordPiece splitting on the
uncommon surname "Okafor":

```json
{
  "entities": [
    { "label": "PERSON", "text": "Elena Vasquez", "score": 0.97, "start": 36, "end": 49 },
    { "label": "ORG",    "text": "Northbridge Diagnostics", "score": 0.93, "start": 63, "end": 86 },
    { "label": "LOC",    "text": "Denver", "score": 0.98, "start": 134, "end": 140 },
    { "label": "DATE",   "text": "11 March 2025", "score": 1.0, "start": 153, "end": 166 },
    { "label": "PERSON", "text": "E. Vasquez", "score": 0.89, "start": 168, "end": 178 },
    { "label": "PERSON", "text": "Vasquez", "score": 0.91, "start": 242, "end": 249 },
    { "label": "PERSON", "text": "J. Okafor", "score": 0.61, "start": 262, "end": 271 },
    { "label": "DATE",   "text": "March 14, 2025", "score": 1.0, "start": 275, "end": 289 }
  ]
}
```

`J. Okafor` (0.61), `E. Vasquez` (0.89), and `Vasquez` (0.91) all sit below
the 0.80 HIGH threshold — trigger condition (a) fires, so the Claude
Resolver runs. Dedup here comes from the resolver's own instructions (merge
same-referent surface forms), not from the token-overlap trigger — overlap
between "Elena Vasquez" and "Vasquez" alone is only 0.5, below the 0.6
routing threshold:

```json
{
  "resolved": {
    "canonical_entities": [
      { "label": "PERSON", "canonical_text": "Elena Vasquez",
        "variants": ["Elena Vasquez", "E. Vasquez", "Vasquez"], "confidence": 0.97 },
      { "label": "PERSON", "canonical_text": "J. Okafor",
        "variants": ["J. Okafor"], "confidence": 0.61 },
      { "label": "ORG", "canonical_text": "Northbridge Diagnostics",
        "variants": ["Northbridge Diagnostics"], "confidence": 0.93 },
      { "label": "LOC", "canonical_text": "Denver",
        "variants": ["Denver"], "confidence": 0.98 },
      { "label": "DATE", "canonical_text": "11 March 2025",
        "variants": ["11 March 2025"], "confidence": 1.0 },
      { "label": "DATE", "canonical_text": "March 14, 2025",
        "variants": ["March 14, 2025"], "confidence": 1.0 }
    ],
    "entity_counts": { "PERSON": 2, "ORG": 1, "LOC": 1, "DATE": 2 },
    "resolution_notes": "Merged three surface forms of Elena Vasquez. J. Okafor kept as a separate low-confidence (AMBIGUOUS band) entity — context did not resolve a fuller name."
  },
  "claude_invoked": true
}
```

This same `canonical_entities` list is exactly what the [ValiOOP integration](#valioop-integration)
below turns into `DataResult` records for a real `valioop-core` pipeline run.
See [MODEL_CARD.md](MODEL_CARD.md) for this pipeline's limitations before
relying on it for a document like this one.

## Skills Demonstrated

| Skill | Where |
|-------|-------|
| Token classification | `ner_pipeline.py` — bert-base-NER aggregation |
| DATE hybrid extraction | `ner_pipeline.py` — spaCy secondary pass |
| FastAPI REST design | `main.py` — lifespan, CORSMiddleware, response_model |
| Pydantic v2 schemas | `schemas.py` — ConfigDict, Literal types |
| Claude post-processing | `resolver.py` — Resolver + Synthesizer roles |
| JSON output formatting | `resolver.py` — structured output with retry |
| Entity deduplication | `resolver.py` — surface-form variant merging |
| Pytest with mocking | `tests/test_ner.py` — zero real API calls in CI |
| Cross-project contract adapters | `valioop_adapter.py` — `ToolAdapter` protocol, `importlib.metadata` entry points |

## Interview Q&A

**Q: How does BERT tokenization affect entity span detection?**

BERT uses WordPiece tokenization, which splits uncommon words into subword
tokens (e.g. "Medcore" → "Med", "##core"). When a named entity spans multiple
subword tokens, the NER model must label each sub-token and the `aggregation_strategy`
parameter controls how these are merged. With "simple", the label of the first
sub-token governs the group and scores are averaged. This matters for entity
boundaries: a hyphenated name like "Smith-Jones" may produce split spans that
require post-processing alignment — which is exactly where the Claude Resolver
adds value by canonicalizing incomplete surface forms.

**Q: Why does Claude act as a Resolver rather than running a second classification pass?**

LLMs are unreliable zero-shot token classifiers at span-level precision.
What they excel at is reasoning over structured output to make
deduplication and ambiguity-resolution decisions — tasks that require
reading comprehension rather than sequence labeling. Keeping roles
separated (BERT classifies, Claude resolves) also makes each component
independently testable and replaceable.

## ValiOOP Integration

NER-ET registers as a real Phase ONE (data-producing) tool in the
[ValiOOP](https://github.com/valioop) ecosystem — the same `valioop.tools`
entry-point mechanism `castcsv`, `envcheck`, and the other Phase tools use.
`valioop-core`'s contracts ([`valioop.core.contracts`](https://github.com/valioop/core))
are a generic CI-pipeline-tool schema (`Status`, `Phase`, `Finding`,
`DataResult`, `ToolResult`, `PipelineResult`) — not a document/entity schema —
so NER-ET plugs in by wrapping its own `canonical_entities` as `DataResult`
records, not by inventing a bespoke traceability layer.

`app/valioop_adapter.py` implements the `ToolAdapter` protocol:

```python
class NerEtAdapter:
    name = "ner-et"

    def run(self, config: dict) -> ToolResult:
        # extract -> resolve, same pipeline /extract uses
        ...
        return ToolResult(
            tool="ner-et", phase=Phase.ONE, status=Status.OK,
            payload=DataResult(records=records, format="ner-entities", ...),
        )
```

Install the optional extra and this becomes discoverable by any
`valioop-core` registry (`registry.discover()` finds it via
`importlib.metadata`, no direct import needed on either side):

```bash
pip install -e ".[valioop]"
```

A `valioop-core` pipeline that includes NER-ET renders it on docforge's
`data-schema.html` page alongside the other data tools, using NER-ET's own
`row_count`/`schema`/`format` — no separate traceability concept required.

Known gap: `resolve_entities` requires `ANTHROPIC_API_KEY` at import time
(see [resolver.py](app/resolver.py)), so the adapter is only importable in an
environment where that's set — same constraint the FastAPI app already has.
