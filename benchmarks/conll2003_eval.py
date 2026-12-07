"""CoNLL-2003 test-split benchmark for the BERT NER stage of NER-ET (CPU only).

Runs app.ner_pipeline's BERT path (dslim/bert-base-NER, same label map and
aggregation) over the CoNLL-2003 test split and scores exact span+label
matches, then routes predicted entities through the confidence bands.

Usage (repo root):
    python benchmarks/conll2003_eval.py                # full test split
    python benchmarks/conll2003_eval.py --limit 100    # timing check

Data: eriktks/conll2003, parquet conversion of the test split (3453 sentences),
downloaded once into benchmarks/.cache/ (git-ignored).
Needs pyarrow, which is benchmark-only and not in requirements.txt:
    uv pip install "pyarrow==16.1.0"   # newer pyarrow requires NumPy 2

Scoring: own exact-match scorer (seqeval is not used). See METRIC POLICY.
The spaCy DATE step is not run: CoNLL-2003 has no DATE class.
The Claude resolver is not run by this script (see the resolver_status field).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.ner_pipeline import _LABEL_MAP  # PER/ORG/LOC only; MISC dropped  # noqa: E402

PARQUET_URL = (
    "https://huggingface.co/datasets/eriktks/conll2003/resolve/"
    "refs%2Fconvert%2Fparquet/conll2003/test/0000.parquet"
)
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
NER_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
LABELS = ["PERSON", "ORG", "LOC"]
HIGH_CONFIDENCE = 0.80   # same threshold as app/main.py
AMBIGUOUS_FLOOR = 0.55   # LOW is below this


def band_of(score: float) -> str:
    if score >= HIGH_CONFIDENCE:
        return "HIGH"
    if score >= AMBIGUOUS_FLOOR:
        return "AMBIGUOUS"
    return "LOW"


def bio_chunks(tags: list[int]) -> list[tuple[int, int, str]]:
    """BIO tag ids -> (start_tok, end_tok_exclusive, type). I-X after a different
    type or after O starts a new chunk (conlleval convention)."""
    spans: list[tuple[int, int, str]] = []
    cur: list | None = None
    for i, t in enumerate(tags):
        prefix, _, typ = NER_TAGS[t].partition("-")
        if prefix == "O":
            if cur is not None:
                spans.append(tuple(cur))
            cur = None
            continue
        if prefix == "B" or cur is None or cur[2] != typ:
            if cur is not None:
                spans.append(tuple(cur))
            cur = [i, i + 1, typ]
        else:
            cur[1] = i + 1
    if cur is not None:
        spans.append(tuple(cur))
    return spans


def join_tokens(tokens: list[str]) -> tuple[str, list[int], list[int]]:
    """Space-join tokens; return text plus each token's char start/end."""
    starts, ends, pos = [], [], 0
    for tok in tokens:
        starts.append(pos)
        pos += len(tok)
        ends.append(pos)
        pos += 1
    return " ".join(tokens), starts, ends


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    rnd = lambda x: None if x is None else round(x, 4)  # noqa: E731
    return {"tp": tp, "fp": fp, "fn": fn, "precision": rnd(p), "recall": rnd(r), "f1": rnd(f1)}


def fetch_test_parquet() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "conll2003_test.parquet"
    if not path.exists():
        urllib.request.urlretrieve(PARQUET_URL, path)
    return path


def load_test(limit: int | None) -> list[tuple[list[str], list[int]]]:
    import pyarrow.parquet as pq  # benchmark-only dependency

    rows = pq.read_table(fetch_test_parquet()).to_pylist()
    if limit:
        rows = rows[:limit]
    return [(r["tokens"], r["ner_tags"]) for r in rows]


def run(limit: int | None, batch_size: int, aggregation: str = "simple") -> dict:
    """aggregation="simple" is the repo's configuration (app.ner_pipeline).
    Other values are a diagnostic only and do not change the app."""
    if aggregation == "simple":
        from app.ner_pipeline import _get_ner as get_ner
    else:
        from transformers import pipeline

        def get_ner():
            return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy=aggregation)

    data = load_test(limit)
    texts, golds = [], []
    gold_misc_spans = 0
    for tokens, tags in data:
        text, starts, ends = join_tokens(tokens)
        texts.append(text)
        gold = set()
        for s, e, typ in bio_chunks(tags):
            if typ not in _LABEL_MAP:          # MISC: removed from gold (policy A)
                gold_misc_spans += 1
                continue
            gold.add((starts[s], ends[e - 1], _LABEL_MAP[typ]))
        golds.append(gold)
    gold_total = sum(len(g) for g in golds)
    gold_misc_char = set()  # for sensitivity policy B
    for (tokens, tags), text in zip(data, texts):
        _, starts, ends = join_tokens(tokens)
        for s, e, typ in bio_chunks(tags):
            if typ == "MISC":
                gold_misc_char.add((starts[s], ends[e - 1]))

    t_load = time.perf_counter()
    ner = get_ner()
    load_s = time.perf_counter() - t_load

    t0 = time.perf_counter()
    outputs: list = []
    chunk = 256
    for i in range(0, len(texts), chunk):
        outputs.extend(ner(texts[i:i + chunk], batch_size=batch_size))
        print(f"  inferred {min(i + chunk, len(texts))}/{len(texts)} sentences", flush=True)
    infer_s = time.perf_counter() - t0

    counts = {lab: {"tp": 0, "fp": 0, "fn": 0} for lab in LABELS}
    band_n = {b: 0 for b in ("HIGH", "AMBIGUOUS", "LOW")}
    band_ok = dict(band_n)
    pred_total = dropped_non_pmo = misc_collisions = 0

    for gold, out in zip(golds, outputs):
        preds = []
        for e in out:
            label = _LABEL_MAP.get(e["entity_group"])
            if label is None:                  # MISC predictions dropped by the pipeline
                dropped_non_pmo += 1
                continue
            preds.append((int(e["start"]), int(e["end"]), label, float(e["score"])))
        pred_total += len(preds)
        matched = set()
        for s, e_, lab, score in preds:
            b = band_of(score)
            band_n[b] += 1
            if (s, e_, lab) in gold:
                counts[lab]["tp"] += 1
                band_ok[b] += 1
                matched.add((s, e_, lab))
            else:
                counts[lab]["fp"] += 1
                if (s, e_) in gold_misc_char:
                    misc_collisions += 1
        for s, e_, lab in gold - matched:
            counts[lab]["fn"] += 1

    per_class = {lab: prf(**counts[lab]) for lab in LABELS}
    micro_c = {k: sum(counts[lab][k] for lab in LABELS) for k in ("tp", "fp", "fn")}
    micro = prf(**micro_c)
    # Sensitivity (policy B): FPs that exactly coincide with a gold MISC span are not counted.
    micro_b = prf(micro_c["tp"], micro_c["fp"] - misc_collisions, micro_c["fn"])

    bands = {}
    for b in ("HIGH", "AMBIGUOUS", "LOW"):
        n = band_n[b]
        bands[b] = {
            "predicted": n,
            "share": round(n / pred_total, 4) if pred_total else None,
            "correct": band_ok[b],
            "precision": round(band_ok[b] / n, 4) if n else None,
        }

    key_present = bool(os.getenv("ANTHROPIC_API_KEY"))
    return {
        "benchmark": "CoNLL-2003 test split, dslim/bert-base-NER stage of NER-ET",
        "dataset_source": "huggingface eriktks/conll2003 (parquet conversion, test split)",
        "model": "dslim/bert-base-NER",
        "aggregation_strategy": aggregation,
        "sentences": len(data),
        "gold_entities_scored": gold_total,
        "gold_misc_spans_excluded": gold_misc_spans,
        "predicted_entities": pred_total,
        "pipeline_dropped_misc_predictions": dropped_non_pmo,
        "per_class": per_class,
        "micro": micro,
        "sensitivity_misc_collisions_not_penalised": {
            "misc_colliding_fps": misc_collisions,
            "micro": micro_b,
        },
        "confidence_bands": bands,
        "resolver_status": (
            "not run: ANTHROPIC_API_KEY not set" if not key_present
            else "not run: resolver span scoring is not implemented in this script"
        ),
        "timing": {
            "model_load_s": round(load_s, 1),
            "inference_s": round(infer_s, 1),
            "sentences_per_s": round(len(data) / infer_s, 2) if infer_s else None,
            "batch_size": batch_size,
            "device": "cpu",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "transformers": version("transformers"),
            "torch": version("torch"),
        },
        "metric_policy": (
            "Exact match of (char start, char end, label). Gold: BIO chunks of CoNLL "
            "ner_tags, PER->PERSON, ORG->ORG, LOC->LOC; MISC gold spans removed (policy A). "
            "Predicted MISC is dropped by the pipeline. Predicted PERSON/ORG/LOC spans that "
            "exactly match a removed gold MISC span count as FP (reported as misc_colliding_fps); "
            "policy B (sensitivity) does not penalise them."
        ),
    }


def to_markdown(r: dict) -> str:
    fmt = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
    lines = [
        "# CoNLL-2003 test split: BERT NER stage (dslim/bert-base-NER)", "",
        f"Sentences: {r['sentences']} | gold entities scored: {r['gold_entities_scored']} "
        f"(MISC excluded: {r['gold_misc_spans_excluded']}) | predicted: {r['predicted_entities']}", "",
        "## Entity-level exact match (span + label)", "",
        "| Class | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for lab, m in {**r["per_class"], "micro (overall)": r["micro"]}.items():
        lines.append(f"| {lab} | {m['tp']} | {m['fp']} | {m['fn']} | {fmt(m['precision'])} | "
                     f"{fmt(m['recall'])} | {fmt(m['f1'])} |")
    s = r["sensitivity_misc_collisions_not_penalised"]
    lines += ["", f"Sensitivity (MISC-colliding FPs not penalised, {s['misc_colliding_fps']} such FPs): "
              f"micro P {fmt(s['micro']['precision'])}, R {fmt(s['micro']['recall'])}, "
              f"F1 {fmt(s['micro']['f1'])}", "",
              "## Confidence bands (predicted entities)", "",
              "| Band | Predicted | Share | Correct | Precision |", "|---|---|---|---|---|"]
    for b, v in r["confidence_bands"].items():
        lines.append(f"| {b} | {v['predicted']} | {fmt(v['share'])} | {v['correct']} | {fmt(v['precision'])} |")
    lines += ["", f"Resolver: {r['resolver_status']}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--aggregation", default="simple", choices=["simple", "first"])
    args = ap.parse_args()

    result = run(args.limit, args.batch_size, args.aggregation)
    suffix = "" if args.aggregation == "simple" else f"_{args.aggregation}_aggregation_diagnostic"
    if args.limit:
        print(json.dumps(result["timing"], indent=2))
        print(f"sentences={result['sentences']} micro_f1={result['micro']['f1']}")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"conll2003_results{suffix}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / f"conll2003_results{suffix}.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))


if __name__ == "__main__":
    main()
