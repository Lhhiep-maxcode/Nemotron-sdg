# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pluggable text embedder — used when clustering from raw JSONL (source: jsonl).

The other source (lancedb) reads PRECOMPUTED vectors and skips embedding entirely.
When we DO embed, prefer a HOSTED embedding model:

  - ``cohere`` : hosted Cohere-style /v2/embed endpoint (Nemotron-3-Embed on Lepton).
                 Reachable anywhere; the default hosted embedder.
  - ``nim``    : the retriever's own OpenAI-style /v1/embeddings (llama-nemotron-embed-1b-v2
                 at :8001, input_type=passage) — the SAME space the index uses (host-local).
  - ``minilm`` : local sentence-transformers fallback (256-tok, different space) — only
                 for a corpus with no hosted embedder available.

All return L2-normalized float32 vectors so the cluster backends work unchanged.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
import os
from typing import Any, Callable, List, Optional

import httpx

from ..progress import log, progress_bar
from .storage import VectorCache, embedding_signature


def _l2_normalize(mat):
    import numpy as np
    a = np.asarray(mat, dtype="float32")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (a / norms).astype("float32")


def minilm_embedder(model_name: str = "", *, progress: bool = False) -> Callable[[List[str]], Any]:
    from ..query_prep.embed import embed_texts  # MiniLM, already L2-normalized
    return lambda texts: embed_texts(texts, model_name, progress=progress)


def _http_embedder(endpoint, make_payload, parse_vectors, *, backend, api_key_env,
                   batch_size, concurrency, timeout, retries, progress, cache_dir=None, cache_key=None):
    """Bound HTTP requests and restore batch results to their original row offsets."""
    if batch_size < 1 or concurrency < 1 or retries < 1 or timeout <= 0:
        raise ValueError("Embedding batch_size, concurrency, retries, and timeout must be positive")
    key = os.environ.get(api_key_env, "") if api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def embed_all(texts):
        import numpy as np

        output = None
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        with ExitStack() as stack:
            cache = VectorCache(cache_dir, cache_key) if cache_dir is not None else None
            if cache is not None:
                stack.callback(cache.close)
            bar = stack.enter_context(progress_bar(total=len(texts), desc=f"Embed source ({backend})",
                                                    unit="record", enabled=progress))
            restored = np.zeros(len(texts), dtype=bool)
            if cache is not None:
                for index, vector in cache.cached(texts):
                    if output is None:
                        output = np.empty((len(texts), len(vector)), dtype="float32")
                    if output.shape[1] != len(vector):
                        raise ValueError("Cached embedding dimensions are inconsistent")
                    output[index] = vector
                    restored[index] = True
                bar.update(int(restored.sum()))
                log(f"[embedding] restored {int(restored.sum())}/{len(texts)} vectors from cache")
            pending = np.flatnonzero(~restored).tolist()
            if not pending:
                return output
            batches = iter(range(0, len(pending), batch_size))
            async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits,
                                          follow_redirects=True) as client:
                async def worker():
                    nonlocal output
                    for start in batches:
                        # next(batches) has no await: each async worker takes a
                        # distinct batch, with at most `concurrency` in flight.
                        indices = pending[start:start + batch_size]
                        batch = [texts[index] or " " for index in indices]
                        for attempt in range(retries):
                            try:
                                response = await client.post(endpoint, json=make_payload(batch))
                                response.raise_for_status()
                                vectors = np.asarray(parse_vectors(response.json()), dtype="float32")
                                if vectors.ndim != 2 or vectors.shape[0] != len(batch) or vectors.shape[1] == 0:
                                    raise ValueError(f"Embedding batch {start // batch_size + 1}: "
                                                     f"expected {len(batch)} vectors, got shape {vectors.shape}")
                                vectors = _l2_normalize(vectors)
                                if output is None:
                                    output = np.empty((len(texts), vectors.shape[1]), dtype="float32")
                                elif output.shape[1] != vectors.shape[1]:
                                    raise ValueError("Embedding dimensions changed between batches")
                                output[indices] = vectors
                                if cache is not None:
                                    cache.save(batch, vectors)
                                bar.update(len(batch))
                                break
                            except httpx.HTTPError as exc:
                                status = getattr(getattr(exc, "response", None), "status_code", None)
                                log(f"[embedding] batch {start // batch_size + 1}: {type(exc).__name__}, "
                                    f"status={status}, attempt {attempt + 1}/{retries}")
                                if attempt == retries - 1:
                                    raise
                                await asyncio.sleep(2 * (attempt + 1))

                count = min(concurrency, (len(pending) + batch_size - 1) // batch_size)
                tasks = [asyncio.create_task(worker()) for _ in range(count)]
                try:
                    await asyncio.gather(*tasks)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
        return output

    def embed(texts):
        import numpy as np

        log(f"[embedding] backend={backend}, records={len(texts)}, batch_size={batch_size}, "
            f"concurrency={concurrency}")
        if not texts:
            return np.empty((0, 0), dtype="float32")
        return asyncio.run(embed_all(texts))

    return embed


def nim_embedder(model: str, endpoint: str, api_key_env: str = "", *, input_type: str = "passage",
                 batch_size: int = 64, timeout: int = 120,
                 progress: bool = False, concurrency: int = 1, retries: int = 1,
                 cache_dir=None, cache_key=None) -> Callable[[List[str]], Any]:
    """OpenAI-style /v1/embeddings client (NVIDIA embedding NIM). ``endpoint`` is the base
    (…/v1). ``input_type`` is the NIM passage/query hint used by the retriever's ingester."""
    url = endpoint.rstrip("/") + "/embeddings"

    def payload(batch):
        body = {"model": model, "input": batch}
        if input_type:
            body["input_type"] = input_type
        return body

    def parse(body):
        data = sorted(body["data"], key=lambda item: item.get("index", 0))
        if all("index" in item for item in data) and [item["index"] for item in data] != list(range(len(data))):
            raise ValueError("Embedding response has duplicate or missing row indices")
        return [item["embedding"] for item in data]

    return _http_embedder(url, payload, parse, backend="NIM", api_key_env=api_key_env,
                          batch_size=batch_size, concurrency=concurrency, timeout=timeout,
                          retries=retries, progress=progress, cache_dir=cache_dir,
                          cache_key=cache_key or embedding_signature(
                              {"backend": "nim", "endpoint": endpoint, "model": model, "input_type": input_type}))


def cohere_embedder(endpoint: str, *, input_type: str = "document", api_key_env: str = "",
                    batch_size: int = 64, timeout: int = 120,
                    retries: int = 3, progress: bool = False, concurrency: int = 1,
                    cache_dir=None, cache_key=None) -> Callable[[List[str]], Any]:
    """Hosted Cohere-style /v2/embed endpoint (e.g. Nemotron-3-Embed on Lepton/vLLM).

    Request  {"texts": [...], "input_type": "document"|"query"}
    Response {"embeddings": {"float": [[...]]}}   (already L2-normalized)
    Use ``document`` for chunks (== the model's "passage: " prefix).
    """
    return _http_embedder(endpoint, lambda batch: {"texts": batch, "input_type": input_type},
                          lambda body: body["embeddings"]["float"], backend="Cohere",
                          api_key_env=api_key_env, batch_size=batch_size, concurrency=concurrency,
                          timeout=timeout, retries=retries, progress=progress, cache_dir=cache_dir,
                          cache_key=cache_key or embedding_signature(
                              {"backend": "cohere", "endpoint": endpoint, "input_type": input_type}))


def make_embedder(cfg: Optional[dict] = None, *, progress: bool = False, cache_dir=None) -> Callable[[List[str]], Any]:
    """Resolve an embedder from a config dict (only used for source: jsonl).

    cfg keys: backend ("cohere"|"nim"|"minilm"), endpoint, model, api_key_env,
    input_type, batch_size, concurrency, timeout, retries. Defaults to local MiniLM
    only if nothing is configured. HTTP concurrency defaults to one request.
    """
    cfg = cfg or {}
    backend = (cfg.get("backend") or "minilm").lower()
    if backend in ("cohere", "v2embed"):
        return cohere_embedder(cfg["endpoint"], input_type=cfg.get("input_type", "document"),
                               api_key_env=cfg.get("api_key_env", ""),
                               batch_size=int(cfg.get("batch_size", 64)), progress=progress,
                               concurrency=int(cfg.get("concurrency", 1)),
                               timeout=float(cfg.get("timeout", 120)), retries=int(cfg.get("retries", 3)),
                               cache_dir=cache_dir, cache_key=embedding_signature(cfg))
    if backend == "nim":
        return nim_embedder(cfg.get("model", ""), cfg["endpoint"], cfg.get("api_key_env", ""),
                            input_type=cfg.get("input_type", "passage"),
                            batch_size=int(cfg.get("batch_size", 64)), progress=progress,
                            concurrency=int(cfg.get("concurrency", 1)),
                            timeout=float(cfg.get("timeout", 120)), retries=int(cfg.get("retries", 1)),
                            cache_dir=cache_dir, cache_key=embedding_signature(cfg))
    return minilm_embedder(cfg.get("model", ""), progress=progress)
