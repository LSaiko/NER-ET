"""Unit tests for app.ner_pipeline aggregation. No model download: pipeline is mocked."""
import app.ner_pipeline as ner_pipeline


def test_ner_pipeline_uses_first_aggregation(monkeypatch):
    import transformers

    captured = {}

    def fake_pipeline(task, model, aggregation_strategy):
        captured.update(task=task, model=model, aggregation_strategy=aggregation_strategy)
        return lambda text: []

    monkeypatch.setattr(transformers, "pipeline", fake_pipeline)
    # Bypass the lru_cache so the factory body actually runs.
    ner_pipeline._get_ner.__wrapped__()
    assert captured == {
        "task": "ner",
        "model": "dslim/bert-base-NER",
        "aggregation_strategy": "first",
    }


def test_multi_subword_name_yields_one_entity(monkeypatch):
    # Shape of "first" aggregation output for a two-word name: one span, one label.
    text = "Nadim Ladki scored."

    def fake_ner(_text):
        return [{"entity_group": "PER", "word": "Nadim Ladki", "score": 0.99, "start": 0, "end": 11}]

    class _NoDates:
        ents = []

    monkeypatch.setattr(ner_pipeline, "_get_ner", lambda: fake_ner)
    monkeypatch.setattr(ner_pipeline, "_get_nlp", lambda: lambda _t: _NoDates())

    out = ner_pipeline.extract_entities(text)
    persons = [e for e in out if e["label"] == "PERSON"]
    assert len(persons) == 1
    assert persons[0]["text"] == "Nadim Ladki"
    assert (persons[0]["start"], persons[0]["end"]) == (0, 11)
