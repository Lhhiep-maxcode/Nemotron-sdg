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

"""Prepare one cached source pool, then stream resumable synthetic questions."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, ExitStack
import math
import os
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional

from .corpus import stream_chunks
from .embedder import make_embedder
from .generate import agenerate_query, generate_query
from .sampler import build_pool, reusable_units, sample_units
from .storage import PoolCache, QueryStore, embedding_signature, signature, source_signature
from .validate import is_answerable
from ..progress import activity, log as progress_log, progress_bar


def run_query_gen(models: Dict[str, Any], *, source: str = "lancedb", lancedb_cfg=None,
                  chunks_path: str = "", coarse_cfg=None, model_alias: str = "user_model",
                  field_map=None, n_queries=400, queries_per_cluster: int = 4,
                  chunks_per_cluster=None, pool_size=None, candidate_headroom: float = 1.5,
                  max_rounds: int = 3, embed_cfg=None, cluster_algo: str = "kmeans",
                  n_clusters=None, min_cluster_size: int = 5, kind_weights=None,
                  multi_hop_chunks: int = 3, cross_doc: bool = True,
                  require_multi_hop: bool = False, client=None, top_k: int = 4,
                  validate: bool = True, min_coverage: float = 0.35,
                  seed: int = 7, max_workers: int = 8, dry_run: bool = False,
                  log: Callable[[str], None] = progress_log, progress: bool = False,
                  input_total=None, reuse_sources: bool = False, neighbor_pool_size: int = 16,
                  artifact_path=None, output_path=None, checkpoint_config=None) -> List[Dict[str, Any]]:
    if max_workers < 1 or max_rounds < 1 or multi_hop_chunks < 1:
        raise ValueError("max_workers, max_rounds, and multi_hop_chunks must be positive")
    auto_target = n_queries is None or str(n_queries).strip().lower() == "auto"
    if auto_target and source != "jsonl":
        raise ValueError("n_queries: auto requires source: jsonl")
    if require_multi_hop and multi_hop_chunks < 2:
        raise ValueError("Strict multi-hop requires multi_hop_chunks >= 2")
    target = None if auto_target else int(n_queries)
    if target is not None and target < 1:
        raise ValueError("n_queries must be positive or auto")
    if pool_size is not None and str(pool_size).lower() != "all" and int(pool_size) < 1:
        raise ValueError("pool_size must be positive or all")
    if output_path is not None and artifact_path is None:
        artifact_path = Path(output_path).parent / "query_gen_artifacts"
    directory = Path(artifact_path) if artifact_path is not None else None
    source_key = source_signature(source, chunks_path, lancedb_cfg, field_map,
                                   pool_size, coarse_cfg, seed)
    from .prompts import QUERY_GEN_SYSTEM, QUERY_GEN_TURN, KIND_DIRECTIVES
    query_key = signature({"version": 1, "source": source_key,
        "embedding": embedding_signature(embed_cfg), "cluster_algo": cluster_algo,
        "n_clusters": n_clusters, "min_cluster_size": min_cluster_size,
        "queries_per_cluster": queries_per_cluster, "chunks_per_cluster": chunks_per_cluster,
        "model": models.get(model_alias), "kinds": kind_weights,
        "chunks": multi_hop_chunks, "cross_doc": cross_doc, "strict": require_multi_hop,
        "reuse_sources": reuse_sources, "neighbors": neighbor_pool_size,
        "validate": validate, "top_k": top_k, "min_coverage": min_coverage,
        "validation_config": checkpoint_config,
        "prompts": [QUERY_GEN_SYSTEM, QUERY_GEN_TURN, KIND_DIRECTIVES]})

    with ExitStack() as stack:
        with activity("query_gen: open query checkpoint", enabled=progress):
            store = QueryStore(None if dry_run else directory, None if dry_run else output_path, query_key)
        stack.callback(store.close)
        if auto_target and store.source_count is not None:
            target = store.source_count
        if target is not None and store.count >= target and not dry_run:
            log(f"[query_gen] {store.count} questions already checkpointed; skipping source preparation")
            return store.rows(target)
        cache = PoolCache(directory / "source_cache", source_key, progress) \
            if directory is not None and source == "jsonl" else None
        with activity("query_gen: load fixed source pool", enabled=progress):
            cached = cache.load_sources() if cache else None
            if cached:
                chunks, source_count = cached
                log(f"[query_gen] restored {len(chunks)} cached sources (corpus={source_count})")
            elif source == "lancedb":
                from .lancedb_source import read_lancedb
                selected = None if pool_size is None or str(pool_size).lower() == "all" else int(pool_size)
                chunks, precomputed = read_lancedb(lancedb_cfg or {}, pool_size=selected, seed=seed)
                source_count = len(chunks)
            else:
                all_sources = pool_size is None or str(pool_size).lower() == "all"
                selected = None if all_sources else int(pool_size)
                use_coarse = bool(coarse_cfg and coarse_cfg.get("enabled") and not all_sources)
                if coarse_cfg and coarse_cfg.get("enabled") and all_sources:
                    log("[query_gen] pool_size=all: coarse downsampling skipped to retain every source")
                if use_coarse:
                    selected = int(coarse_cfg.get("candidate_size", 10000))
                chunks, source_count = [], 0
                rng = random.Random(seed)
                with progress_bar(total=input_total, desc="Read source JSONL once", unit="record",
                                  enabled=progress) as reading:
                    for chunk in stream_chunks(chunks_path, field_map):
                        source_count += 1
                        if selected is None or len(chunks) < selected:
                            chunks.append(chunk)
                        else:
                            index = rng.randrange(source_count)
                            if index < selected:
                                chunks[index] = chunk
                        reading.update()
                    if progress:
                        reading.total = source_count
                        reading.refresh()
                if source_signature(source, chunks_path, lancedb_cfg, field_map,
                                    pool_size, coarse_cfg, seed) != source_key:
                    raise ValueError("Source changed while reading; retry after the input is stable")
                if use_coarse:
                    from .coarse import coarse_stratified_sample
                    count = len(chunks) if all_sources else int(pool_size)
                    chunks = coarse_stratified_sample(chunks, make_embedder(
                        coarse_cfg.get("embedding") or {"backend": "minilm"}, progress=progress),
                        coarse_k=int(coarse_cfg.get("coarse_k", 64)), sample_size=count, seed=seed)
                if cache and not dry_run:
                    cache.save_sources(chunks, source_count)
        target = source_count if auto_target else target
        if target < 1 or not chunks:
            raise ValueError("No usable source records; check field_map and input data")
        if not dry_run:
            store.set_source_count(source_count)
        if require_multi_hop and (len(chunks) < 2 or (
                cross_doc and len({chunk.doc_id for chunk in chunks if chunk.doc_id}) < 2)):
            raise ValueError("Strict multi-hop requires at least two distinct mapped document IDs")
        per_cluster = chunks_per_cluster or max(queries_per_cluster + 1, queries_per_cluster * 4)
        k = int(n_clusters) if n_clusters else max(1, math.ceil(len(chunks) / per_cluster))
        if require_multi_hop:
            k = min(k, max(1, len(chunks) // max(2, multi_hop_chunks)))
        pool_key = signature({"embedding": embedding_signature(embed_cfg), "algo": cluster_algo,
                               "k": k, "min_cluster_size": min_cluster_size})
        with activity("query_gen: restore cached vectors and clusters", enabled=progress):
            cp = cache.load_pool(pool_key, chunks) if cache else None
        if cp is None:
            with activity("query_gen: embed and cluster source pool once", enabled=progress):
                if source == "lancedb":
                    cp = build_pool(chunks, emb=precomputed, algo=cluster_algo, k=k,
                                    min_cluster_size=min_cluster_size)
                else:
                    vector_cache = directory / "embedding_cache" if directory is not None and not dry_run else None
                    cp = build_pool(chunks, make_embedder(embed_cfg, progress=progress, cache_dir=vector_cache),
                                    algo=cluster_algo, k=k, min_cluster_size=min_cluster_size)
                if cache and not dry_run:
                    cache.save_pool(pool_key, cp)
        log(f"[query_gen] fixed pool={len(chunks)}, clusters={len(set(cp.labels))}; "
            f"target={target}, saved={store.count}, source reuse={'on' if reuse_sources else 'off'}; "
            f"validation={'on' if validate else 'off'}")

        def groups(count, start):
            if reuse_sources:
                return reusable_units(cp, count, start_index=start, kind_weights=kind_weights,
                    multi_hop_chunks=multi_hop_chunks, cross_doc=cross_doc,
                    require_multi_hop=require_multi_hop, neighbor_pool_size=neighbor_pool_size,
                    seed=seed, progress=progress)
            units = sample_units(cp, count, kind_weights=kind_weights,
                multi_hop_chunks=multi_hop_chunks, cross_doc=cross_doc, seed=seed + start)
            if require_multi_hop:
                units = [unit for unit in units if unit.kind == "multi_hop" and len(unit.chunks) >= 2
                         and (not cross_doc or len({ch.doc_id for ch in unit.chunks if ch.doc_id}) >= 2)]
            return iter(units)

        if dry_run:
            import itertools
            for unit in itertools.islice(groups(min(target, 8), 0), 8):
                log(f"[query_gen][dry-run] cluster={unit.cluster_id}, kind={unit.kind}, "
                    f"chunks={len(unit.chunks)}, documents={unit.n_docs}")
            return []

        async def synthesize():
            async with AsyncExitStack() as resources:
                caller = None
                if models:
                    import httpx
                    from openai import AsyncOpenAI
                    mc = models[model_alias]
                    model_client = await resources.enter_async_context(AsyncOpenAI(
                        base_url=mc["base_url"], api_key=os.environ.get(mc.get("api_key_env", ""), "") or "EMPTY",
                        max_retries=4, timeout=120, http_client=httpx.AsyncClient(limits=httpx.Limits(
                            max_connections=max_workers, max_keepalive_connections=max_workers))))

                    async def caller(system, user):
                        response = await model_client.chat.completions.create(model=mc["model"],
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                            **mc.get("params", {}))
                        return response.choices[0].message.content or ""

                with progress_bar(total=target, initial=min(store.count, target),
                                  desc="Saved synthetic queries", unit="question", enabled=progress) as saved:
                    for round_number in range(1, max_rounds + 1):
                        if store.count >= target:
                            break
                        need = target - store.count
                        count = math.ceil(need * candidate_headroom) if validate else need
                        start = store.cursor
                        units = groups(count, start)
                        next_job = start
                        before = store.count
                        goal = asyncio.Event()
                        log(f"[query_gen] pass {round_number}: generating up to {count} candidates "
                            f"for {need} missing queries; using cached source vectors/clusters")
                        with progress_bar(total=count, desc=f"Question attempts (pass {round_number})",
                                          unit="question", enabled=progress) as attempted:
                            async def worker():
                                nonlocal next_job
                                while store.count < target:
                                    try:
                                        unit = next(units)
                                    except StopIteration:
                                        return
                                    job = next_job
                                    next_job += 1
                                    try:
                                        row = await agenerate_query(unit, caller) if models else \
                                            await asyncio.to_thread(generate_query, unit, None)
                                        if row and validate:
                                            coverage = 0.0 if unit.kind == "ambiguous" else min_coverage
                                            answerable = await asyncio.to_thread(is_answerable, row["query"],
                                                unit.chunks, client, top_k=top_k, min_coverage=coverage)
                                            if not answerable:
                                                row = None
                                    except Exception as exc:
                                        log(f"[query_gen] candidate failed: {type(exc).__name__} "
                                            f"(cluster={unit.cluster_id}, status={getattr(exc, 'status_code', None)})")
                                        row = None
                                    if store.count >= target:
                                        return
                                    if store.record(job, row):
                                        saved.update()
                                    attempted.update()
                                    if store.count >= target:
                                        goal.set()
                            tasks = [asyncio.create_task(worker()) for _ in range(min(max_workers, count))]
                            work = asyncio.gather(*tasks)
                            reached = asyncio.create_task(goal.wait())
                            try:
                                await asyncio.wait([work, reached], return_when=asyncio.FIRST_COMPLETED)
                                if reached.done():
                                    work.cancel()
                                else:
                                    await work
                            finally:
                                for task in tasks:
                                    task.cancel()
                                reached.cancel()
                                await asyncio.gather(work, reached, *tasks, return_exceptions=True)
                                close = getattr(units, "close", None)
                                if close:
                                    close()
                        log(f"[query_gen] pass {round_number}: +{store.count - before} unique questions "
                            f"({store.count}/{target} saved)")
                        if store.count == before:
                            log("[query_gen] no new questions this pass; stopping before wasting further requests")
                            break
                return store.rows(target)

        with activity("query_gen: synthesize and save queries", enabled=progress):
            rows = asyncio.run(synthesize())
        if len(rows) < target:
            log(f"[query_gen] only {len(rows)}/{target} queries saved; re-run to resume without re-embedding")
        return rows
