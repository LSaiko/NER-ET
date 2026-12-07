# Architecture overview — NER-ET

## Purpose
REST service that extracts PERSON / ORG / LOC / DATE entities from documents and, when needed, has Claude deduplicate and resolve them. "BERT classifies, Claude resolves." Informational tool; not a medical device.

## Data flow
```
POST /extract {text}
  ├─ dslim/bert-base-NER   -> PERSON, ORG, LOC (token classification)
  ├─ spaCy en_core_web_sm  -> DATE
  └─ trigger check
       if any score < 0.80, or surface-form variants, or entity count > 10
         -> Claude Resolver/Synthesizer (JSON only)
       else -> skip Claude (claude_invoked=false)
  -> NERResponse JSON (entities, resolved, claude_invoked, counts)
```

## Components
| Path | Role |
|---|---|
| `app/main.py` | FastAPI app: `GET /health`, `POST /extract` |
| `app/ner_pipeline.py` | HuggingFace + spaCy inference |
| `app/resolver.py` | Claude Resolver/Synthesizer, model `claude-sonnet-4-6`, structured JSON, retries |
| `app/schemas.py` | Pydantic v2 request/response models |
| `app/valioop_adapter.py` | Adapter exposing NER-ET as a ValiOOP Phase ONE tool |
| `tests/` | `test_ner.py`, `test_valioop_adapter.py`; external calls mocked |
| `Dockerfile`, `.github/workflows/ci.yml` | Container and CI |

## Confidence bands
| Band | Score | Behaviour |
|---|---|---|
| HIGH | >= 0.80 | No Claude call unless variants or count > 10 trigger |
| AMBIGUOUS | 0.55–0.79 | Claude uses surrounding context to resolve |
| LOW | < 0.55 | Claude resolves and flags |

## Claude role boundary
Resolver + Synthesizer only (`CLAUDE.md`): never classifies tokens, never retrieves data. Output is deduplicated canonical entities with variants, counts and notes.

## Constraints
Windows runtime (`num_workers=0`), secrets via `.env`, pathlib only, `max_tokens` <= 300, max 2 retries.

## Risk view (ISO 14971-style, informal)
| Hazard | Control |
|---|---|
| Wrong merge of two different people | Variants preserved in output; notes field; human review |
| Missed entity from sub-word split | Low scores route to Claude; no guarantee of recall |
| Over-reliance in regulated workflows | MODEL_CARD marks out of scope; review required |

## Verification (IEC 62304 language)
Pytest suite and CI provide software verification evidence for the service logic. Extraction accuracy on a labelled corpus: **TODO** (none recorded in repo).
