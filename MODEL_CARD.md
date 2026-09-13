# Model Card — NER-ET

## System Overview
NER-ET is a composite pipeline, not a single trained model:

| Component | Role | Provenance |
|---|---|---|
| `dslim/bert-base-NER` | Token classification (PERSON, ORG, LOC) | Pretrained checkpoint, HuggingFace Hub |
| `en_core_web_sm` (spaCy) | DATE extraction | Pretrained pipeline, spaCy |
| Claude (`claude-sonnet-4-6`) | Dedup + ambiguity resolution + synthesis | Anthropic API, prompted (not fine-tuned) |

No component is trained or fine-tuned in this repo. NER-ET wraps existing
models and adds a resolution layer on top of their raw output.

## Intended Use
Extracting and canonicalizing named entities from short-to-medium documents
(10–50,000 chars) where downstream systems need deduplicated, structured
entity data rather than raw token spans — e.g. feeding a document
traceability or indexing system.

## Out of Scope
- Not a clinical or legal decision-making tool. Entity extraction here is
  informational, not authoritative — outputs should be reviewed before use
  in regulated workflows (see [Worked Example](README.md#worked-example--medical-document) for what that review looks like).
- Not trained or validated on any specific domain corpus (medical, legal,
  financial). Accuracy on jargon-heavy or non-English text is whatever
  `dslim/bert-base-NER`'s general-domain training provides — no domain
  adaptation is done here.
- Not a PII/PHI redaction tool. It labels entities; it does not scrub them.

## Known Limitations
- `dslim/bert-base-NER` is trained on CoNLL-2003 (news-domain English). Its
  MISC label is dropped entirely (see `_LABEL_MAP` in
  [ner_pipeline.py](app/ner_pipeline.py)) rather than mapped, so any
  non-PERSON/ORG/LOC entity type it detects is silently discarded.
- spaCy's DATE detection has no confidence score — all DATE entities are
  assigned `score: 1.0` regardless of actual certainty (see
  [ner_pipeline.py:52](app/ner_pipeline.py)).
- The Claude Resolver only ever *works with* what BERT/spaCy already found —
  per its [SKILL.md](SKILL.md) contract, it cannot introduce entities the
  token classifiers missed, so recall is bounded entirely by the upstream
  models.
- Resolution is heuristic and prompt-driven, not deterministic. Two runs
  over the same ambiguous input can theoretically choose different
  canonical surface forms.

## Confidence Bands
See [SKILL.md](SKILL.md#confidence-bands) — HIGH ≥0.80 entities pass through
untouched; AMBIGUOUS (0.55–0.79) and LOW (<0.55) entities are routed to the
Claude Resolver for context-based confirmation or correction.

## Ethical Considerations
Entity extraction over documents that may contain personal names, health
data, or organizational affiliations carries privacy risk. Do not send real
patient records, PHI, or other regulated personal data to this service
without confirming your deployment meets applicable compliance requirements
(HIPAA, GDPR, etc.) — this repo makes no such guarantee on its own.
