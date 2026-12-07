# Changelog

## 2026-12-06 - CI dependency fix and CoNLL-2003 benchmark

- `requirements.txt`: `spacy==3.7.4` -> `spacy==3.8.7`. CI failed in pip's resolver:
  spacy 3.7.4 needs `typer<0.10`, while the fastapi-cli that `fastapi==0.111.0`
  pulls in needs `typer>=0.12.3`. spacy 3.8.x accepts the newer typer.
- `requirements.txt`: added `numpy==1.26.4`. torch 2.3.1 was built against NumPy 1.x;
  the unpinned resolve pulled NumPy 2.x, and BERT inference then failed with
  `RuntimeError: Numpy is not available`. CI never reached this because tests mock
  the pipeline.
- Added `benchmarks/conll2003_eval.py` (CPU, BERT stage only) with results in
  `benchmarks/results/`, and `tests/test_conll2003_eval.py` for the scorer helpers.
- `.gitignore`: `benchmarks/.cache/` (downloaded CoNLL parquet).
- Finding, not changed here: `app/ner_pipeline.py` uses `aggregation_strategy="simple"`,
  which starts a new entity at every `B-` subword and fragments multi-token names.
  See the Results section of `MODEL_CARD.md`.
