import asyncio
import importlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import pytest

from retrieval_sdg.query_gen.sampler import ClusteredPool, reusable_units
from retrieval_sdg.query_gen.storage import QueryStore
from retrieval_sdg.query_gen.embedder import cohere_embedder


def _prepare(tmp_path, monkeypatch):
    module = importlib.import_module("retrieval_sdg.query_gen.run")
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps({"chunk_id": str(index), "source_id": f"doc-{index}",
                                          "text": f"Context {index}"}) for index in range(12)) + "\n",
                      encoding="utf-8")
    counters = {"read": 0, "embed": 0, "cluster": 0, "query": 0}
    original_stream, original_build = module.stream_chunks, module.build_pool

    def stream(*args, **kwargs):
        counters["read"] += 1
        yield from original_stream(*args, **kwargs)

    def make_embed(*args, **kwargs):
        def embed(texts):
            counters["embed"] += 1
            values = np.asarray([[1, int(text.split()[-1]) + 1] for text in texts], dtype="float32")
            return values / np.linalg.norm(values, axis=1, keepdims=True)
        return embed

    def build(*args, **kwargs):
        counters["cluster"] += 1
        return original_build(*args, **kwargs)

    monkeypatch.setattr(module, "stream_chunks", stream)
    monkeypatch.setattr(module, "make_embedder", make_embed)
    monkeypatch.setattr(module, "build_pool", build)
    kwargs = {"source": "jsonl", "chunks_path": str(source), "pool_size": "all",
              "n_clusters": 1, "reuse_sources": True, "require_multi_hop": True,
              "kind_weights": {"multi_hop": 1}, "validate": False, "max_rounds": 5,
              "max_workers": 3, "artifact_path": tmp_path / "artifacts",
              "output_path": tmp_path / "queries.jsonl", "embed_cfg": {"backend": "fake"}}
    return module, kwargs, counters


def test_pool_is_embedded_once_across_topups_resume_and_target_growth(tmp_path, monkeypatch):
    module, kwargs, counters = _prepare(tmp_path, monkeypatch)
    lock = threading.Lock()

    def generate(unit, caller):
        with lock:
            counters["query"] += 1
            index = counters["query"]
        if index % 7 == 0:
            return None
        return {"query": f"Question {index}", "kind": unit.kind,
                "source_ids": [chunk.id for chunk in unit.chunks]}

    monkeypatch.setattr(module, "generate_query", generate)
    rows = module.run_query_gen({}, n_queries=30, **kwargs)
    assert len(rows) == 30 and counters["query"] > 30
    assert counters["read"] == counters["embed"] == counters["cluster"] == 1
    first = kwargs["output_path"].read_text(encoding="utf-8").splitlines()
    assert len(first) == 30
    kwargs["embed_cfg"] = {"backend": "fake", "concurrency": 8, "batch_size": 32}
    rows = module.run_query_gen({}, n_queries=35, **kwargs)
    assert len(rows) == 35
    assert counters["read"] == counters["embed"] == counters["cluster"] == 1
    assert kwargs["output_path"].read_text(encoding="utf-8").splitlines()[:30] == first
    before = counters.copy()
    with kwargs["output_path"].open("a", encoding="utf-8") as output:
        output.write('{"partial":')
    module.run_query_gen({}, n_queries=35, **kwargs)
    assert len(kwargs["output_path"].read_text(encoding="utf-8").splitlines()) == 35
    assert counters == before
    changed = {**kwargs, "embed_cfg": {"backend": "fake", "model": "different"}}
    with pytest.raises(ValueError, match="settings/source changed"):
        module.run_query_gen({}, n_queries=40, **changed)
    with Path(kwargs["chunks_path"]).open("a", encoding="utf-8") as output:
        output.write('{"chunk_id":"new","source_id":"new","text":"New context"}\n')
    with pytest.raises(ValueError, match="settings/source changed"):
        module.run_query_gen({}, n_queries=40, **kwargs)
    assert len(kwargs["output_path"].read_text(encoding="utf-8").splitlines()) == 35


def test_reusable_groups_exceed_pool_size_and_resume_deterministically():
    from retrieval_sdg.query_gen.corpus import Chunk
    chunks = [Chunk(str(index), str(index), f"doc-{index}") for index in range(8)]
    vectors = np.asarray([[1, index + 1] for index in range(8)], dtype="float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    pool = ClusteredPool(chunks, [0] * 8, vectors)
    options = {"require_multi_hop": True, "cross_doc": True, "seed": 7}
    units = list(reusable_units(pool, 50, **options))
    assert len(units) == 50
    assert len({unit.chunks[0].id for unit in units[:8]}) == 8
    assert all(len(unit.chunks) == 3 and unit.n_docs == 3 for unit in units)
    signatures = [tuple(chunk.id for chunk in unit.chunks) for unit in units]
    assert len(set(signatures)) > 8
    resumed = list(reusable_units(pool, 10, start_index=30, **options))
    assert [tuple(chunk.id for chunk in unit.chunks) for unit in resumed] == signatures[30:40]


def test_partial_embedding_batches_are_restored_without_repeating_requests(tmp_path, monkeypatch):
    attempts = {}
    failed = False

    async def handler(request):
        nonlocal failed
        texts = json.loads(request.content)["texts"]
        text = texts[0]
        attempts[text] = attempts.get(text, 0) + 1
        if text == "two" and not failed:
            failed = True
            return httpx.Response(500, json={"error": "temporary"})
        mapping = {"one": [1, 0], "two": [0, 1], "three": [1, 1]}
        return httpx.Response(200, json={"embeddings": {"float": [mapping[text] for text in texts]}})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(handler), **kwargs))
    options = {"batch_size": 1, "retries": 1, "cache_dir": tmp_path}
    with pytest.raises(httpx.HTTPStatusError):
        cohere_embedder("http://embed/local", concurrency=1, **options)(["one", "two", "three"])
    vectors = cohere_embedder("http://embed/local", concurrency=8, **options)(["one", "two", "three"])
    assert attempts == {"one": 1, "two": 2, "three": 1}
    np.testing.assert_allclose(vectors, np.asarray([[1, 0], [0, 1], [2 ** -0.5, 2 ** -0.5]]), rtol=1e-6)


def test_native_async_queries_stream_and_resume_after_failure(tmp_path, monkeypatch):
    module, kwargs, counters = _prepare(tmp_path, monkeypatch)
    calls, active, peak = 0, 0, 0
    phase = 1

    async def handler(request):
        nonlocal calls, active, peak
        index = calls
        calls += 1
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.01 if phase == 2 or index == 0 else 10)
            return httpx.Response(200, json={"id": f"q-{index}", "object": "chat.completion", "created": 0,
                "model": "mock", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps({"query": f"Question {index}"})}}]})
        finally:
            active -= 1

    original_client = httpx.AsyncClient
    class MockClient(original_client):
        def __init__(self, **settings):
            super().__init__(transport=httpx.MockTransport(handler), **settings)
    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    original_record = QueryStore.record

    def interrupt_after_save(self, job, row):
        added = original_record(self, job, row)
        if phase == 1 and added:
            assert kwargs["output_path"].read_text(encoding="utf-8").count("\n") == 1
            raise RuntimeError("simulated interruption after durable save")
        return added

    monkeypatch.setattr(QueryStore, "record", interrupt_after_save)
    models = {"user_model": {"model": "mock", "base_url": "http://model/v1", "params": {}}}
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="simulated interruption"):
        module.run_query_gen(models, n_queries=5, **kwargs)
    assert active == 0 and time.monotonic() - start < 5
    first = kwargs["output_path"].read_text(encoding="utf-8").splitlines()
    phase = 2
    rows = module.run_query_gen(models, n_queries=5, **kwargs)
    assert len(rows) == 5 and len({row["query"] for row in rows}) == 5
    assert kwargs["output_path"].read_text(encoding="utf-8").splitlines()[:1] == first
    assert counters["read"] == counters["embed"] == counters["cluster"] == 1
    assert peak <= kwargs["max_workers"] and active == 0


def test_query_writer_lock_and_untracked_output_protection(tmp_path):
    output = tmp_path / "queries.jsonl"
    first = QueryStore(tmp_path / "artifacts", output, "same")
    try:
        with pytest.raises(Exception, match="locked"):
            QueryStore(tmp_path / "artifacts", output, "same")
    finally:
        first.close()
    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text('{"query":"old"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no query checkpoint"):
        QueryStore(tmp_path / "new-artifacts", unknown, "different")


def test_auto_target_counts_full_corpus_once_even_with_a_bounded_cached_pool(tmp_path, monkeypatch):
    module, kwargs, counters = _prepare(tmp_path, monkeypatch)
    kwargs["pool_size"] = 2

    def generate(unit, caller):
        counters["query"] += 1
        return {"query": f"Auto question {counters['query']}"}

    monkeypatch.setattr(module, "generate_query", generate)
    assert len(module.run_query_gen({}, n_queries="auto", **kwargs)) == 12
    assert counters["read"] == counters["embed"] == counters["cluster"] == 1
    before = counters.copy()
    monkeypatch.setattr("retrieval_sdg.query_gen.storage.PoolCache.load_sources",
                        lambda *args: pytest.fail("completed auto target needs no source reload"))
    assert len(module.run_query_gen({}, n_queries="auto", **kwargs)) == 12
    assert counters == before


def test_dry_run_does_not_write_cache_or_queries(tmp_path, monkeypatch):
    module, kwargs, counters = _prepare(tmp_path, monkeypatch)
    assert module.run_query_gen({}, n_queries=5, dry_run=True, **kwargs) == []
    assert counters["query"] == 0
    assert not kwargs["artifact_path"].exists()
    assert not kwargs["output_path"].exists()


def test_cli_query_checkpoint_flows_into_single_turn_multihop_generation(tmp_path_factory):
    root = tmp_path_factory.mktemp("qcli")
    counts = {"embedding": 0, "questions": 0, "assistant": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/embed":
                with lock:
                    counts["embedding"] += 1
                vectors = [[1, int(text.split()[-1]) + 1] for text in body["texts"]]
                response = {"embeddings": {"float": vectors}}
            elif self.path == "/retrieve":
                response = {"chunks": [{"id": "evidence", "text": "Supporting evidence", "doc_id": "source"}]}
            else:
                if body["model"] == "questions":
                    with lock:
                        counts["questions"] += 1
                        index = counts["questions"]
                    message = {"role": "assistant", "content": json.dumps({"query": f"Question {index}"})}
                else:
                    with lock:
                        counts["assistant"] += 1
                    hops = sum(message["role"] == "tool" for message in body["messages"])
                    message = {"role": "assistant", "content": "Final answer [evidence]."}
                    if hops < 3:
                        message = {"role": "assistant", "content": "", "tool_calls": [{
                            "id": f"call_{hops}", "type": "function", "function": {
                                "name": "search", "arguments": '{"query":"evidence"}'}}]}
                response = {"id": "local", "object": "chat.completion", "created": 0,
                            "model": body["model"], "choices": [{"index": 0, "message": message,
                                                                       "finish_reason": "stop"}]}
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    source = root / "source.jsonl"
    source.write_text("\n".join(json.dumps({"id": str(index), "content": f"Context {index}"})
                                for index in range(8)) + "\n", encoding="utf-8")
    tools = [{"function": {"name": "search", "parameters": {"type": "object",
              "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    cfg = {"exp_root": str(root), "exp_name": "run", "progress": True, "tools": tools,
           "persona": {"enabled": False}, "providers": [{"name": "local", "endpoint": endpoint + "/v1"}],
           "models": [{"alias": alias, "provider": "local", "model": "questions" if alias == "user_model"
                       else "assistant", "inference_parameters": {"max_tokens": 128}}
                      for alias in ("user_model", "assistant_model", "aux_response_model", "judge_model")],
           "query_gen": {"source": "jsonl", "chunks_path": str(source), "n_queries": 6,
                         "pool_size": "all", "reuse_sources": True, "max_rounds": 1, "max_workers": 2,
                         "field_map": {"text_field": "content", "id_field": "id", "doc_id_field": "id"},
                         "require_multi_hop": True, "kind_weights": {"multi_hop": 1}, "validate": False,
                         "clustering": {"k": 1}, "embedding": {"backend": "cohere", "endpoint": endpoint + "/embed",
                                                                    "concurrency": 2, "batch_size": 2}},
           "query_prep": {"embedding_enabled": False},
           "retrieval": {"endpoint": endpoint + "/retrieve", "tools": ["search"],
                         "field_map": {"results_path": "chunks"}},
           "engine": {"num_samples": 5, "num_process": 1, "concurrency_per_process": 2,
                      "min_turns": 1, "max_turns": 1, "min_hops": 3, "max_steps": 5,
                      "strict_min_hops": True, "force_first_tool": True, "allow_clarify": False,
                      "persona_voice": False, "gate_query": False, "inline_judge": False}}
    config = root / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "pipeline.py"), "--config", str(config)]

    def run(stage):
        result = subprocess.run(command + ["--stage", stage], capture_output=True, encoding="utf-8", timeout=60,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    try:
        run("query_gen")
        assert counts["embedding"] == 4 and counts["questions"] == 6
        assert len((root / "run/output/queries.jsonl").read_text().splitlines()) == 6
        all_result = run("all")
        assert "already checkpointed; skipping source preparation" in all_result.stderr
        assert counts["embedding"] == 4 and counts["questions"] == 6
        rows = [json.loads(line) for line in (root / "run/output/raw.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 5 and all(row["hops_taken"] == 3 for row in rows)
        assert all(sum(message["role"] == "user" for message in row["messages"]) == 1 for row in rows)
        before = counts.copy()
        run("all")
        assert counts == before
    finally:
        server.shutdown()
        server.server_close()
