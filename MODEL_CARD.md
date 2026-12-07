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

<!-- results-section:begin -->
## Results: CoNLL-2003 test split (BERT stage only)

Reproduce: `python benchmarks/conll2003_eval.py` (CPU, about 2 minutes for 3453 sentences).
Raw output: [`benchmarks/results/conll2003_results.json`](benchmarks/results/conll2003_results.json)
and [`.md`](benchmarks/results/conll2003_results.md).

**What was evaluated:** the BERT path of `app/ner_pipeline.py` (`dslim/bert-base-NER`) on the 3453
sentences of the CoNLL-2003 test split, under two aggregation settings. The app now uses
`aggregation_strategy="first"`, the second configuration below. The `simple` run is kept as the
previous configuration for comparison.

**What was not evaluated:** the spaCy DATE step (CoNLL-2003 has no DATE class, so DATE is out of
scope); the Claude resolver (`ANTHROPIC_API_KEY` was not set, so it was not run and no claim is made
about it); the FastAPI layer and `/extract` end to end.

**Scoring:** exact match of (char start, char end, label). Gold BIO chunks map PER->PERSON, ORG->ORG,
LOC->LOC. Own scorer (seqeval not used).
- MISC policy: gold MISC spans (702) are removed from the gold set, and the pipeline drops predicted MISC.
  Predicted PERSON/ORG/LOC spans that exactly match a removed gold MISC span count as false positives
  (452 such cases). A sensitivity run that does not penalise them gives micro F1 0.6875.

### Before and after: entity-level results (micro and per class)

| Class | `simple` (previous) P / R / F1 | `first` (current app) P / R / F1 |
|---|---|---|
| PERSON | 0.3712 / 0.5857 / 0.4544 | 0.8041 / 0.9264 / 0.8609 |
| ORG | 0.7234 / 0.8218 / 0.7694 | 0.8659 / 0.8977 / 0.8815 |
| LOC | 0.7512 / 0.8381 / 0.7923 | 0.9128 / 0.9221 / 0.9174 |
| **Micro** | 0.5890 / 0.7501 / **0.6598** | 0.8590 / 0.9153 / **0.8863** |
| Micro TP / FP / FN | 3710 / 2589 / 1236 | 4527 / 743 / 419 |

Micro F1 rises from 0.6598 to 0.8863. Most of the gain comes from PERSON, where `simple`
fragmented multi-token names.

Raw output: [`conll2003_results.json`](benchmarks/results/conll2003_results.json) (`simple`) and
[`conll2003_results_first_aggregation_diagnostic.json`](benchmarks/results/conll2003_results_first_aggregation_diagnostic.json)
(`first`; the filename predates the switch and is kept as is).

### Confidence bands (HIGH >= 0.80, AMBIGUOUS 0.55-0.79, LOW < 0.55)

| Config | Band | Predicted | Share | Correct | Precision |
|---|---|---|---|---|---|
| `simple` (previous) | HIGH | 5866 | 93.1% | 3655 | 0.6231 |
| `simple` (previous) | AMBIGUOUS | 326 | 5.2% | 53 | 0.1626 |
| `simple` (previous) | LOW | 107 | 1.7% | 2 | 0.0187 |
| `first` (current) | HIGH | 5099 | 96.8% | 4478 | 0.8782 |
| `first` (current) | AMBIGUOUS | 125 | 2.4% | 37 | 0.2960 |
| `first` (current) | LOW | 46 | 0.9% | 12 | 0.2609 |

The `simple` run has 6299 predicted entities and the `first` run has 5270, because fragments are
no longer counted as separate predictions. Under `first`, the AMBIGUOUS and LOW bands still have
low precision (0.30 and 0.26). Routing those entities to the Claude resolver is not validated by
this benchmark, because the resolver was not run.

**Finding:** `simple` aggregation starts a new entity at each `B-` subword token, so multi-token
names are split (for example "Nadim Ladki" becomes four fragments, and "JAPAN" becomes `J` + `##AP`).
The app now uses `first`, which gives each word the label of its first subword, so a multi-token
name stays one span.

### Limitations
- `dslim/bert-base-NER` was fine-tuned on the CoNLL-2003 training split. The test split is held out
  from its training, but it is the same distribution, so these numbers are in-domain, not an
  out-of-domain estimate.
- News-domain, cased English only. All-caps headlines are a known weak spot.
- Exact character-span matching is stricter than token-level scoring. Tokenisation differences
  (hyphenated names, subword boundaries) count as errors.
- One deterministic CPU run per configuration. No confidence intervals were computed.
- Band precision for AMBIGUOUS and LOW rests on 326 and 107 predictions. It shows that these bands
  are unreliable on this data. It does not show that the resolver would improve them, because the
  resolver was not evaluated.
- This is a measurement of error rates on a public benchmark. It is not clinical or regulatory
  validation. Any ISO 14971 risk analysis or IEC 62304 software verification would need its own
  evidence; this section is an input to that, not a substitute.
<!-- results-section:end -->
