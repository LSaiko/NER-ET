"""Unit tests for the CoNLL-2003 benchmark helpers (no model, no network)."""
from benchmarks.conll2003_eval import band_of, bio_chunks, join_tokens, prf


def test_bio_chunks_conll_first_sentence_tags():
    # "SOCCER - JAPAN GET LUCKY WIN , CHINA IN SURPRISE DEFEAT ."
    tags = [0, 0, 5, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert bio_chunks(tags) == [(2, 3, "LOC"), (7, 8, "PER")]


def test_bio_chunks_type_change_and_orphan_i_start_new_chunks():
    # B-ORG I-ORG I-LOC (type change) ; I-PER with no B (orphan) -> new chunk
    tags = [3, 4, 6, 0, 2]
    assert bio_chunks(tags) == [(0, 2, "ORG"), (2, 3, "LOC"), (4, 5, "PER")]


def test_join_tokens_offsets_match_text():
    text, starts, ends = join_tokens(["New", "York", "."])
    assert text == "New York ."
    assert [text[s:e] for s, e in zip(starts, ends)] == ["New", "York", "."]


def test_band_boundaries():
    assert band_of(0.80) == "HIGH"
    assert band_of(0.7999) == "AMBIGUOUS"
    assert band_of(0.55) == "AMBIGUOUS"
    assert band_of(0.5499) == "LOW"


def test_prf_handles_empty_denominators():
    m = prf(tp=2, fp=2, fn=0)
    assert m["precision"] == 0.5 and m["recall"] == 1.0 and m["f1"] == 0.6667
    empty = prf(0, 0, 0)
    assert empty["precision"] is None and empty["f1"] is None
