import builtins
import importlib
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import httpx

import pipeline
from retrieval_sdg.query_gen.corpus import Chunk, count_chunks, reservoir_sample
from retrieval_sdg.query_gen.embedder import cohere_embedder, nim_embedder


def test_source_progress_total_uses_usable_jsonl_rows(tmp_path, capsys):
    source = tmp_path / "input.jsonl"
    source.write_text('{"lawId":"one","content":"First"}\n'
                      '{"lawId":"two","content":"Second"}\n'
                      '{"lawId":"empty","content":""}\ninvalid\n', encoding="utf-8")
    mapping = {"id_field": "lawId", "text_field": "content"}
    count = count_chunks(str(source), mapping, progress=True)
    sampled = reservoir_sample(str(source), 1, field_map=mapping, progress=True, total=count)
    assert count == 2 and len(sampled) == 1
    output = capsys.readouterr().err
    assert "Read source JSONL" in output and "2/2" in output


@pytest.mark.parametrize("backend", ["cohere", "nim"])
def test_embedding_progress_counts_records_in_each_batch(monkeypatch, capsys, backend):
    calls = []

    def post(request):
        payload = json.loads(request.content)
        calls.append((str(request.url), payload))
        size = len(payload["texts"] if backend == "cohere" else payload["input"])
        body = {"embeddings": {"float": [[1.0, 0.0]] * size}} if backend == "cohere" else {
            "data": [{"index": i, "embedding": [1.0, 0.0]} for i in reversed(range(size))]}
        return httpx.Response(200, json=body)

    original_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(post), **kwargs))
    embed = cohere_embedder("http://local/v2/embed", batch_size=2, progress=True) if backend == "cohere" else \
        nim_embedder("model", "http://local/v1", batch_size=2, progress=True)
    result = embed(["one", "two", "three"])
    assert result.shape == (3, 2)
    assert len(calls) == 2
    assert "3/3" in capsys.readouterr().err


def _mock_query_pool(monkeypatch, tmp_path):
    module = importlib.import_module("retrieval_sdg.query_gen.run")
    chunks = [Chunk("first", "First text"), Chunk("second", "Second text")]
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(json.dumps({"chunk_id": chunk.id, "text": chunk.text})
                                for chunk in chunks), encoding="utf-8")
    monkeypatch.setattr(module, "build_pool", lambda *args, **kwargs: SimpleNamespace(labels=[0, 0]))
    units = [SimpleNamespace(index=i, cluster_id=0, kind="factual") for i in range(2)]
    monkeypatch.setattr(module, "sample_units", lambda *args, **kwargs: units)
    return module, source


def test_question_progress_advances_before_slow_first_result_in_completion_order(tmp_path, monkeypatch):
    module, source = _mock_query_pool(monkeypatch, tmp_path)
    release = threading.Event()
    bars = []
    original_bar = module.progress_bar

    def capture_bar(*args, **kwargs):
        bar = original_bar(*args, **kwargs)
        if kwargs.get("unit") == "question":
            bars.append(bar)
        return bar

    def generate(unit, caller):
        if unit.index == 0:
            assert release.wait(5)
        return {"query": str(unit.index)}

    monkeypatch.setattr(module, "progress_bar", capture_bar)
    monkeypatch.setattr(module, "generate_query", generate)
    results = []
    worker = threading.Thread(target=lambda: results.extend(module.run_query_gen(
        {}, source="jsonl", chunks_path=str(source), n_queries=2, validate=False,
        max_workers=2, max_rounds=1, progress=True, log=lambda message: None)))
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while (not bars or bars[0].n != 1) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert bars and bars[0].n == 1
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(timeout=5)
    assert results == [{"query": "1"}, {"query": "0"}]


def test_query_failure_is_logged_instead_of_silently_dropped(tmp_path, monkeypatch):
    module, source = _mock_query_pool(monkeypatch, tmp_path)

    def generate(unit, caller):
        if unit.index == 0:
            raise ConnectionError("private error details")
        return {"query": "ok"}

    messages = []
    monkeypatch.setattr(module, "generate_query", generate)
    results = module.run_query_gen({}, source="jsonl", chunks_path=str(source), n_queries=2,
                                   validate=False, max_rounds=1, log=messages.append)
    assert results == [{"query": "ok"}]
    assert any("ConnectionError" in message for message in messages)
    assert any("validation=off" in message for message in messages)
    assert not any("private error details" in message for message in messages)


def test_provider_config_fails_before_expensive_preparation(tmp_path, monkeypatch, capsys):
    pytest.importorskip("data_designer")
    config = tmp_path / "invalid.json"
    config.write_text(json.dumps({"providers": [{"name": "local", "endpoint": "http://local/v1",
                                                "verify_ssl": False}]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "--config", str(config)])
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert error.value.code == 2
    output = capsys.readouterr().err
    assert "unsupported fields" in output and "verify_ssl" in output


@pytest.mark.parametrize("enabled", [True, False])
def test_slow_startup_import_reports_heartbeat_before_query_generation(
        tmp_path, monkeypatch, capsys, enabled):
    progress = importlib.import_module("retrieval_sdg.progress")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"exp_root": str(tmp_path / "experiments"),
                                  "providers": [{"name": "local", "endpoint": "http://local/v1"}],
                                  "query_gen": {"chunks_path": "unused.jsonl"}}), encoding="utf-8")
    heartbeat = threading.Event()
    imports, generated = [], []
    original_log = progress.log
    original_import = builtins.__import__
    original_clock = time.monotonic
    started = original_clock()
    # Exercise the real heartbeat thread without waiting thirty seconds.
    monkeypatch.setattr(progress.time, "monotonic", lambda: (original_clock() - started) * 100)

    def capture_log(message):
        original_log(message)
        if "[pipeline: load Data Designer configuration] still running" in message:
            heartbeat.set()

    class Provider:
        model_fields = {"name": None, "endpoint": None}

        def __init__(self, **kwargs):
            pass

    def slow_import(name, *args, **kwargs):
        if name == "data_designer.config":
            imports.append(name)
            output = capsys.readouterr().err
            assert "[pipeline] output=" in output
            assert f"[pipeline] progress={'on' if enabled else 'off'}" in output
            if enabled:
                assert "[pipeline: load Data Designer configuration] starting" in output
                assert heartbeat.wait(5), "startup was silent during the blocked import"
            else:
                assert "starting" not in output
            return SimpleNamespace(config=SimpleNamespace(ModelProvider=Provider))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(progress, "log", capture_log)
    monkeypatch.setattr(builtins, "__import__", slow_import)
    monkeypatch.setattr(pipeline, "run_query_gen", lambda *args: generated.append(True))
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "--config", str(config), "--stage", "query_gen",
                                      "--progress" if enabled else "--no-progress"])
    pipeline.main()
    assert imports == ["data_designer.config"] and generated == [True]
    assert heartbeat.is_set() is enabled
    output = capsys.readouterr().err
    if enabled:
        assert "[pipeline: load Data Designer configuration] finished" in output
    else:
        assert "still running" not in output and "elapsed" not in output
