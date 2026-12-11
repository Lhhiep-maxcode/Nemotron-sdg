import asyncio
import json
import time

import httpx
import numpy as np
import pytest

import pipeline
from retrieval_sdg.query_gen import embedder


def _mock_http_client(monkeypatch, handler):
    original_client = httpx.AsyncClient
    settings = []

    def client(**kwargs):
        settings.append(kwargs)
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return settings


@pytest.mark.parametrize("backend", ["cohere", "nim"])
def test_async_batches_are_bounded_and_vectors_keep_input_order(monkeypatch, capsys, backend):
    active, peak = 0, 0
    finished = []

    async def handler(request):
        nonlocal active, peak
        body = json.loads(request.content)
        batch = body["texts"] if backend == "cohere" else body["input"]
        start = int(batch[0])
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.08 if start == 0 else 0.01)
            vectors = [[float(text) + 1, 1.0] for text in batch]
            finished.append(start)
            payload = {"embeddings": {"float": vectors}} if backend == "cohere" else {
                "data": [{"index": index, "embedding": vectors[index]}
                         for index in reversed(range(len(vectors)))]}
            return httpx.Response(200, json=payload)
        finally:
            active -= 1

    settings = _mock_http_client(monkeypatch, handler)
    cfg = {"backend": backend, "endpoint": "http://local/v2/embed" if backend == "cohere" else "http://local/v1",
           "model": "mock", "concurrency": 2, "batch_size": 2, "timeout": 5, "retries": 1}
    vectors = embedder.make_embedder(cfg, progress=True)([str(index) for index in range(7)])
    expected = np.asarray([[index + 1, 1.0] for index in range(7)], dtype="float32")
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(vectors, expected, rtol=1e-6)
    assert peak == 2 and active == 0
    assert finished[0] != 0 and sorted(finished) == [0, 2, 4, 6]
    assert settings[0]["limits"].max_connections == 2
    assert settings[0]["timeout"] == 5
    assert "7/7" in capsys.readouterr().err


def test_failed_batch_cancels_other_requests_without_waiting_for_timeout(monkeypatch):
    cancelled = []

    async def handler(request):
        text = json.loads(request.content)["texts"][0]
        if text == "fail":
            await asyncio.sleep(0.01)
            return httpx.Response(500, json={"error": "temporary"})
        try:
            await asyncio.sleep(10)
            return httpx.Response(200, json={"embeddings": {"float": [[1, 0]]}})
        except asyncio.CancelledError:
            cancelled.append(text)
            raise

    _mock_http_client(monkeypatch, handler)
    started = time.monotonic()
    with pytest.raises(httpx.HTTPStatusError):
        embedder.cohere_embedder("http://local/embed", batch_size=1, concurrency=2,
                                 retries=1)(["fail", "slow", "not-started"])
    assert cancelled == ["slow"]
    assert time.monotonic() - started < 2


def test_retry_updates_progress_only_after_success(monkeypatch, capsys):
    attempts = 0

    async def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "busy"})
        return httpx.Response(200, json={"embeddings": {"float": [[1, 0], [0, 1]]}})

    _mock_http_client(monkeypatch, handler)
    original_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: original_sleep(0))
    vectors = embedder.cohere_embedder("http://local/embed", batch_size=2, concurrency=2,
                                       retries=2, progress=True)(["one", "two"])
    assert vectors.shape == (2, 2) and attempts == 2
    output = capsys.readouterr().err
    assert "attempt 1/2" in output and "2/2" in output
    assert "4/2" not in output


def test_bad_embedding_response_fails_instead_of_misaligning_contexts(monkeypatch):
    _mock_http_client(monkeypatch, lambda request: httpx.Response(
        200, json={"embeddings": {"float": [[1, 0]]}}))
    with pytest.raises(ValueError, match="expected 2 vectors"):
        embedder.cohere_embedder("http://local/embed", batch_size=2)(["one", "two"])


@pytest.mark.parametrize("setting", ["concurrency", "batch_size", "timeout", "retries"])
def test_invalid_embedding_limits_are_rejected(setting):
    cfg = {"backend": "cohere", "endpoint": "http://local/embed", setting: 0}
    with pytest.raises(ValueError, match="must be positive"):
        embedder.make_embedder(cfg)


def test_question_preparation_uses_no_model_or_dedup_and_shows_progress(tmp_path, monkeypatch, capsys):
    cfg = {"tools": [], "persona": {"enabled": False}, "progress": True,
           "exp_root": str(tmp_path), "exp_name": "no-model",
           "query_prep": {"embedding_enabled": False}, "engine": {"num_samples": 3}}
    paths = pipeline.exp_paths(cfg, tmp_path)
    paths["output"].mkdir(parents=True)
    rows = [{"query": "Same question", "kind": "multi_hop", "cluster_id": 0},
            {"query": "Same question", "kind": "multi_hop", "cluster_id": "source-b"},
            {"query": "Another question", "kind": "multi_hop"}, {"query": " "}]
    paths["queries"].write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")

    def no_model(*args, **kwargs):
        pytest.fail("query preparation must not dedup, embed, or re-cluster")

    monkeypatch.setattr(pipeline, "dedup", no_model)
    monkeypatch.setattr(pipeline, "cluster_queries", no_model)
    monkeypatch.setattr("retrieval_sdg.query_prep.embed.embed_texts", no_model)
    result = pipeline.run_query_prep(cfg, tmp_path, None)
    seeds = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
    assert len(seeds) == 3
    assert [seed["cluster_id"] for seed in seeds] == ["0", "source-b", "c000"]
    assert [seed["query"] for seed in seeds].count("Same question") == 2
    output = capsys.readouterr().err
    for label in ("Load query JSONL", "Prepare questions (no embedding)", "Format seeds", "Save seed JSONL"):
        assert label in output
    assert "4/4" in output and "3/3" in output
