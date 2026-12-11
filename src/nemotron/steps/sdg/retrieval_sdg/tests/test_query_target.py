"""Automatic query targets use the same records the corpus reader can consume."""

import json
import sys

import pytest

import pipeline


@pytest.mark.parametrize("value", ["auto", None])
def test_auto_counts_usable_rows_with_content_mapping(tmp_path, value):
    rows = [
        {"id": "one", "content": "First document"},
        {"id": "two", "content": "Second document"},
        {"content": "Missing ID"},
        {"id": "empty", "content": "  "},
        {"id": "wrong", "text": "Wrong text field"},
        None,
        ["Not an object"],
    ]
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)) + "\ninvalid JSON\n\n", encoding="utf-8")
    cfg = {"source": "jsonl", "chunks_path": "input.jsonl", "n_queries": value,
           "field_map": {"text_field": "content", "id_field": "id", "doc_id_field": "id"}}
    assert pipeline._query_target(cfg, tmp_path, None) == 2


def test_limit_and_explicit_targets_do_not_open_the_source(tmp_path):
    cfg = {"source": "jsonl", "chunks_path": "missing.jsonl", "n_queries": "auto"}
    assert pipeline._query_target(cfg, tmp_path, 5) == 5
    cfg["n_queries"] = 2000
    assert pipeline._query_target(cfg, tmp_path, None) == 2000
    cfg["n_queries"] = "100"
    assert pipeline._query_target(cfg, tmp_path, None) == 100
    cfg.pop("n_queries")
    assert pipeline._query_target(cfg, tmp_path, None) == 400


def test_auto_rejects_empty_input_and_unsupported_source(tmp_path):
    (tmp_path / "empty.jsonl").write_text("\n", encoding="utf-8")
    cfg = {"source": "jsonl", "chunks_path": "empty.jsonl", "n_queries": "auto"}
    with pytest.raises(SystemExit, match="target is zero"):
        pipeline._query_target(cfg, tmp_path, None)
    cfg["source"] = "lancedb"
    with pytest.raises(SystemExit, match="requires source: jsonl"):
        pipeline._query_target(cfg, tmp_path, None)


def test_all_passes_auto_count_to_generation_and_keeps_prepared_queries(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text('{"id":"one","content":"One"}\n{"id":"two","content":"Two"}\n', encoding="utf-8")
    cfg = {"exp_name": "auto", "exp_root": str(tmp_path / "experiments"), "models": [], "tools": [],
           "query_gen": {"source": "jsonl", "chunks_path": "input.jsonl", "n_queries": "auto",
                         "validate": False, "field_map": {"text_field": "content", "id_field": "id"}}}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    seen = {}

    def generate_queries(models, **kwargs):
        seen["target"] = kwargs["n_queries"]
        rows = [{"query": "Generated question one"}, {"query": "Generated question two"}]
        kwargs["output_path"].write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        return rows

    def prepare_queries(config, base, limit):
        seen["prep_target"] = config["query_prep"]["sample"]["n_target"]
        paths = pipeline.exp_paths(config, base)
        assert len(paths["queries"].read_text(encoding="utf-8").splitlines()) == 2
        paths["seeds"].write_text('{"query":"Prepared question"}\n', encoding="utf-8")
        return paths["seeds"]

    def generate_conversations(config, base, seeds, limit):
        seen["generated"] = seeds.exists()

    monkeypatch.setattr("retrieval_sdg.query_gen.run_query_gen", generate_queries)
    monkeypatch.setattr(pipeline, "run_query_prep", prepare_queries)
    monkeypatch.setattr(pipeline, "run_generate", generate_conversations)
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "--config", str(config), "--stage", "all"])
    pipeline.main()
    assert seen == {"target": "auto", "prep_target": None, "generated": True}
