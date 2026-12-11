#!/usr/bin/env python3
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

"""Orchestrator — query_prep -> conversation generation -> raw trajectories.

    Stage A (query_prep, offline, MiniLM only):
        queries.jsonl (query source) -> dedup -> cluster -> sample -> seeds.jsonl
    Stage B (generate, Data Designer):
        seeds.jsonl -> per-row multi-turn trajectory (HTTP retrieval + inline judge)
                    -> experiments/<exp_name>/output/raw.jsonl

Judging/filtering into the final SFT set is a SEPARATE, re-runnable stage
(``evaluate.py``) so you can re-judge without regenerating.

    python pipeline.py --config config/pipeline.yaml --stage query_prep
    python pipeline.py --config config/pipeline.yaml --stage generate
    python pipeline.py --config config/pipeline.yaml --stage all --limit 5
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from retrieval_sdg.query_prep import cluster_queries, dedup, sample  # noqa: E402
from retrieval_sdg.progress import activity, log, progress_bar  # noqa: E402


# engine-block keys that are I/O, not ConversationSimulatorConfig knobs (popped before splat)
_ENGINE_IO = {"input", "output", "column_name", "metadata_fields", "resume", "artifact_path",
              "max_parallel_workers", "buffer_size", "num_process", "concurrency_per_process", "num_samples"}


def _resolve(base: Path, p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (base / pp).resolve()


def exp_paths(cfg: Dict[str, Any], base: Path) -> Dict[str, Path]:
    """Every run artifact lives under <exp_root>/<exp_name>/. Paths derive from exp_name
    (no per-stage path config). The corpus (query_gen.chunks_path) stays external."""
    root = _resolve(base, str(cfg.get("exp_root", "../experiments")))
    exp = root / str(cfg.get("exp_name") or "default")
    out = exp / "output"
    return {"exp": exp, "output": out, "artifacts": exp / "artifacts",
            "queries": out / "queries.jsonl", "seeds": out / "seeds.jsonl",
            "raw": out / "raw.jsonl", "sft": out / "sft.jsonl", "summary": out / "summary.json"}


def _build_model_clients(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    prov = {p["name"]: p for p in cfg.get("providers", [])}
    for m in cfg.get("models", []):
        p = prov.get(m.get("provider"), {})
        out[m["alias"]] = {"model": m["model"], "base_url": p.get("endpoint", ""),
                           "api_key_env": p.get("api_key", "NVIDIA_API_KEY"),
                           "params": dict(m.get("inference_parameters", {}))}
    return out


# ── Stage 0: query_gen (optional; corpus -> synthesized seed queries) ─────────
def _query_target(qg: Dict[str, Any], base: Path, limit: Optional[int], *, progress: bool = False) -> int:
    value = limit if limit is not None else qg.get("n_queries", 400)
    if value is None or str(value).strip().lower() == "auto":
        if qg.get("source", "lancedb") != "jsonl" or not qg.get("chunks_path"):
            raise SystemExit("[query_gen] n_queries: auto requires source: jsonl and chunks_path.")
        from retrieval_sdg.query_gen.corpus import count_chunks
        source = _resolve(base, qg["chunks_path"])
        value = count_chunks(str(source), field_map=qg.get("field_map"), progress=progress)
        qg["_input_count"] = value
        log(f"[query_gen] auto target: {value} usable input records from {source}")
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise SystemExit("[query_gen] n_queries must be a positive integer or auto.") from None
    if count < 1:
        raise SystemExit("[query_gen] query target is zero or negative; check the input and field_map.")
    return count


def run_query_gen(cfg: Dict[str, Any], base: Path, limit: Optional[int]) -> Path:
    qg = cfg.get("query_gen", {})
    source = qg.get("source", "lancedb")
    if source == "jsonl" and not qg.get("chunks_path"):
        raise SystemExit("[query_gen] source: jsonl needs query_gen.chunks_path (the corpus JSONL).")
    if source == "lancedb" and not qg.get("lancedb", {}).get("uri"):
        raise SystemExit("[query_gen] source: lancedb needs query_gen.lancedb.uri + table.")
    chunks_path = str(_resolve(base, qg["chunks_path"])) if qg.get("chunks_path") else ""
    enabled = bool(cfg.get("progress", True))
    log(f"[query_gen] source={source}, input={chunks_path or qg.get('lancedb')}")
    n_queries = _query_target(qg, base, limit, progress=enabled)
    if source == "jsonl" and (enabled or qg.get("require_multi_hop")) and "_input_count" not in qg:
        from retrieval_sdg.query_gen.corpus import count_chunks
        qg["_input_count"] = count_chunks(chunks_path, field_map=qg.get("field_map"), progress=enabled)
    if source == "jsonl" and qg.get("_input_count") == 0:
        raise SystemExit("[query_gen] no usable input records; check text/ID fields in field_map.")
    requested = cfg.get("engine", {}).get("num_samples")
    if source == "jsonl" and qg.get("require_multi_hop") and requested is not None:
        # Strict multi-hop groups consume at least two source records per unit.
        maximum = (qg["_input_count"] // 2) * int(qg.get("max_rounds", 3))
        required = min(int(requested), int(limit)) if limit is not None else int(requested)
        if required > maximum:
            raise SystemExit(f"[query_gen] source/round capacity is at most {maximum} multi-hop questions, "
                             f"below {required} requested samples. Increase source data or max_rounds.")
    log(f"[query_gen] target={n_queries}; embedding backend={qg.get('embedding', {}).get('backend', 'minilm')}")
    out_path = exp_paths(cfg, base)["queries"]
    models = _build_model_clients(cfg)

    client = None
    r = cfg.get("retrieval", {})
    if qg.get("validate", True) and r.get("endpoint"):
        from retrieval_sdg.retrieval.client import HttpRetrievalClient
        client = HttpRetrievalClient(r["endpoint"], oversample_factor=r.get("oversample_factor", 2),
                                     timeout=r.get("timeout", 30), field_map=r.get("field_map", {}),
                                     headers=r.get("headers") or None,
                                     max_retries=r.get("max_retries", 2))
    elif qg.get("validate", True):
        log("[query_gen] WARNING: validate requested but no retrieval.endpoint — "
              "queries will NOT be answerability-checked.")

    cl = qg.get("clustering", {})
    from retrieval_sdg.query_gen import run_query_gen as _run
    seeds = _run(models,
                 source=source,
                 lancedb_cfg=qg.get("lancedb"),
                 chunks_path=chunks_path,
                 coarse_cfg=qg.get("coarse"),
                 model_alias=qg.get("model_alias", "user_model"),
                 field_map=qg.get("field_map"),
                 n_queries=n_queries,
                 queries_per_cluster=int(qg.get("queries_per_cluster", 4)),
                 chunks_per_cluster=qg.get("chunks_per_cluster"),
                 pool_size=qg.get("pool_size"),          # None => derived from n_queries
                 candidate_headroom=float(qg.get("candidate_headroom", 1.5)),
                 max_rounds=int(qg.get("max_rounds", 3)),
                 embed_cfg=qg.get("embedding"),
                 cluster_algo=cl.get("algo", "kmeans"), n_clusters=cl.get("k"),
                 min_cluster_size=int(cl.get("min_cluster_size", 5)),
                 kind_weights=qg.get("kind_weights"),
                 multi_hop_chunks=int(qg.get("multi_hop_chunks", 3)),
                 cross_doc=bool(qg.get("cross_doc", True)),
                 require_multi_hop=bool(qg.get("require_multi_hop", False)),
                 client=client, top_k=int(r.get("top_k", 4)),
                 validate=qg.get("validate", True) and client is not None,
                 min_coverage=float(qg.get("min_coverage", 0.35)),
                 seed=int(qg.get("seed", 7)), max_workers=int(qg.get("max_workers", 8)),
                 dry_run=bool(qg.get("_dry_run", False)), progress=enabled,
                 input_total=qg.get("_input_count"))
    if qg.get("_dry_run"):
        return out_path                                    # diagnostics only; nothing written
    if not seeds:                                          # never clobber input_path with an empty file
        raise SystemExit(f"[query_gen] produced 0 queries; refusing to overwrite {out_path}. "
                         "Check the source, endpoint, and validation settings.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in progress_bar(seeds, total=len(seeds), desc="Save query JSONL", unit="question", enabled=enabled):
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    log(f"[query_gen] wrote {len(seeds)} queries -> {out_path}")
    return out_path


# ── Stage A: query_prep ───────────────────────────────────────────────────────
def run_query_prep(cfg: Dict[str, Any], base: Path, limit: Optional[int]) -> Path:
    qp = cfg.get("query_prep", {})
    enabled = bool(cfg.get("progress", True))
    field = qp.get("query_field", "query")
    p = exp_paths(cfg, base)
    inp, seeds_path = p["queries"], p["seeds"]           # reads query_gen's queries; missing => error
    if not inp.exists():
        raise SystemExit(f"[query_prep] queries not found: {inp}\n"
                         "  run --stage query_gen first (or drop your queries there).")

    log(f"[query_prep] loading questions from {inp}")
    with activity("query_prep: count query JSONL", enabled=enabled), inp.open(encoding="utf-8") as source:
        query_count = sum(1 for line in source if line.strip())
    with inp.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in progress_bar(
            (line for line in source if line.strip()), total=query_count,
            desc="Load query JSONL", unit="question", enabled=enabled)]
    rows = [r if isinstance(r, dict) else {field: r} for r in rows]
    log(f"[query_prep] loaded {len(rows)} queries from {inp}")

    dd_cfg = qp.get("dedup", {})
    embedding_enabled = bool(qp.get("embedding_enabled", True))
    if embedding_enabled:
        with activity(f"query_prep: deduplicate {len(rows)} queries", enabled=enabled):
            kept = dedup(rows, threshold=dd_cfg.get("threshold", 0.92),
                         model_name=dd_cfg.get("embed_model", ""), query_field=field)
        log(f"[query_prep] deduped -> {len(kept)}")
    else:
        log("[query_prep] embedding off: questions assumed unique; keeping source cluster IDs")
        kept = []
        for row in progress_bar(rows, total=len(rows), desc="Prepare questions (no embedding)",
                                unit="question", enabled=enabled):
            if not str(row.get(field, "") or "").strip():
                continue
            cluster_id = row.get("cluster_id")
            row["cluster_id"] = str(cluster_id) if cluster_id is not None and cluster_id != "" else "c000"
            kept.append(row)

    sm = qp.get("sample", {})
    n_target = limit or sm.get("n_target")
    requested = cfg.get("engine", {}).get("num_samples")
    if requested is not None:
        n_target = min(int(requested), int(limit)) if limit is not None else int(requested)
        if n_target < 1:
            raise SystemExit("[query_prep] engine.num_samples must be positive.")
        if len(kept) < n_target:
            kind = "distinct" if embedding_enabled else "usable"
            raise SystemExit(f"[query_prep] only {len(kept)}/{n_target} {kind} questions available. "
                             "Increase query_gen.n_queries/max_rounds or provide more usable source data; "
                             "conversation generation has not started.")

    if embedding_enabled:
        cl = qp.get("clustering", {})
        with activity(f"query_prep: embed/cluster {len(kept)} queries", enabled=enabled):
            labels = cluster_queries(kept, algo=cl.get("algo", "kmeans"), k=cl.get("k"),
                                     min_cluster_size=cl.get("min_cluster_size", 5),
                                     model_name=dd_cfg.get("embed_model", ""), query_field=field)
        for r, lab in zip(kept, labels):
            r["cluster_id"] = f"c{lab:03d}"
    log(f"[query_prep] {len({row.get('cluster_id') for row in kept})} question groups")

    with activity("query_prep: select seeds", enabled=enabled):
        picked = sample(kept, n_target, seed=sm.get("seed", 7))
    log(f"[query_prep] sampled -> {len(picked)}")

    # Build seed rows. When persona.hf_dataset / local_path is set, attach one
    # persona per seed here (generator reads the "persona" column). Otherwise the
    # DD Person sampler may fill it at generate time.
    tools_json = json.dumps(cfg["tools"], ensure_ascii=False)
    seeds: List[Dict[str, Any]] = [
        {"query": str(r.get(field, "")), "cluster_id": r.get("cluster_id", ""),
         "kind": r.get("kind", ""),   # -> planner opening kind (vague => clarify)
         "tools": tools_json}
        for r in progress_bar(picked, total=len(picked), desc="Format seeds", unit="sample", enabled=enabled)
    ]
    pcfg = cfg.get("persona", {}) or {}
    if pcfg.get("enabled", True):
        from retrieval_sdg.core.persona_loader import attach_personas_to_seeds, persona_source_is_external
        if persona_source_is_external(pcfg):
            with activity("query_prep: load/attach personas", enabled=enabled):
                seeds = attach_personas_to_seeds(seeds, pcfg, base=base)

    seeds_path.parent.mkdir(parents=True, exist_ok=True)
    with seeds_path.open("w", encoding="utf-8") as f:
        for row in progress_bar(seeds, total=len(seeds), desc="Save seed JSONL", unit="sample", enabled=enabled):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"[query_prep] wrote {len(seeds)} seeds -> {seeds_path}")
    return seeds_path


# ── Stage B: conversation generation (Data Designer) ──────────────────────────
def build_config_builder(cfg: Dict[str, Any], seed_path: Path, concurrency: Optional[int] = None):
    import data_designer.config as dd
    from retrieval_sdg.conversation.config import ConversationSimulatorConfig
    from retrieval_sdg.core.persona_loader import persona_source_is_external

    model_configs = [
        dd.ModelConfig(alias=m["alias"], model=m["model"], provider=m.get("provider", "nvidia"),
                       skip_health_check=True,
                       inference_parameters=dd.ChatCompletionInferenceParams(
                           **{**dict(m.get("inference_parameters", {})),
                              **({"max_parallel_requests": concurrency} if concurrency else {})}))
        for m in cfg["models"]
    ]

    cb = dd.DataDesignerConfigBuilder(model_configs=model_configs)
    cb.with_seed_dataset(dd.LocalFileSeedSource(path=str(seed_path)),
                         sampling_strategy=dd.SamplingStrategy.SHUFFLE)

    # Persona source priority:
    #   1) persona.hf_dataset / local_path — already on seeds from query_prep; skip DD sampler
    #   2) DD Person sampler (NGC-managed locales) when enabled and no external source
    pcfg = cfg.get("persona", {}) or {}
    if pcfg.get("enabled", True) and not persona_source_is_external(pcfg):
        # Locale must be downloaded once: `data-designer download personas --locale <locale>`.
        cb.add_column(dd.SamplerColumnConfig(
            name="persona",                              # matches ConversationSimulatorConfig.persona_column
            sampler_type=dd.SamplerType.PERSON,
            params=dd.PersonSamplerParams(
                locale=pcfg.get("locale", "en_IN"),
                with_synthetic_personas=bool(pcfg.get("with_synthetic_personas", True)))))
    elif persona_source_is_external(pcfg):
        log("[generate] using personas from seeds (hf_dataset/local_path); DD Person sampler off")
    r = cfg.get("retrieval", {})
    eng = cfg.get("engine", {})
    knobs: Dict[str, Any] = {k: v for k, v in eng.items() if k not in _ENGINE_IO}   # I/O keys aren't config knobs
    knobs.update(retrieval_endpoint=r.get("endpoint", ""), retrieval_tools=r.get("tools", ["search"]),
                 retrieval_field_map=r.get("field_map", {}), retrieval_timeout=r.get("timeout", 30),
                 retrieval_max_retries=r.get("max_retries", 2),
                 retrieval_headers=r.get("headers", {}), top_k=r.get("top_k", 4),
                 oversample_factor=r.get("oversample_factor", 2))
    knobs["model_clients"] = _build_model_clients(cfg)
    name = eng.get("column_name", cfg.get("column_name", "conversation_messages"))
    cb.add_column(ConversationSimulatorConfig(name=name, **knobs))
    return cb


def run_generate(cfg: Dict[str, Any], base: Path, seed_path: Path, limit: Optional[int]) -> Path:
    from retrieval_sdg.execution import run_incremental

    paths = exp_paths(cfg, base)
    out = run_incremental(cfg, seed_path, paths["raw"], paths["artifacts"] / "generate", limit)
    log("  next — judge & filter into the final SFT set:")
    log("    python evaluate.py --config config/pipeline.yaml --judge")
    return out


def _records(result) -> List[Dict[str, Any]]:
    if hasattr(result, "load_dataset"):
        ds = result.load_dataset()
        return ds.to_dict("records") if hasattr(ds, "to_dict") else list(ds)
    for attr in ("dataset", "records", "data"):
        obj = getattr(result, attr, None)
        if obj is not None:
            return obj.to_dict("records") if hasattr(obj, "to_dict") else list(obj)
    return list(result)


# ── driver ────────────────────────────────────────────────────────────────────
def _cancel_run(signum, frame):
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, _cancel_run)
    ap = argparse.ArgumentParser(description="retrieval_sdg pipeline (query_prep + conversation gen).")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--stage", choices=["query_gen", "query_prep", "generate", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="cap generated queries / sampled seeds / rows")
    ap.add_argument("--dry-run", action="store_true",
                    help="query_gen only: embed+cluster+sample and print diagnostics, no LLM/tokens, no write")
    ap.add_argument("--resume", choices=["never", "if_possible", "always"], default=None,
                    help="generate stage: skip individually checkpointed samples (overrides engine.resume)")
    ap.add_argument("--num-process", type=int, default=None, help="number of generation processes")
    ap.add_argument("--concurrency-per-process", type=int, default=None,
                    help="maximum simultaneous seed conversations in each process")
    ap.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None,
                    help="show tqdm progress (default: enabled; --no-progress disables bars)")
    args = ap.parse_args()

    log(f"[pipeline] config={args.config.resolve()}, stage={args.stage}")
    from omegaconf import OmegaConf
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    base = args.config.resolve().parent
    if args.progress is not None:
        cfg["progress"] = args.progress
    if cfg.get("providers"):
        import data_designer.config as dd
        for provider in cfg["providers"]:
            unsupported = set(provider) - set(dd.ModelProvider.model_fields)
            if unsupported:
                ap.error(f"provider {provider.get('name')}: unsupported fields {sorted(unsupported)}; "
                         "remove them before running")
            dd.ModelProvider(**provider)  # fail before expensive question preparation
    if args.resume is not None:                         # CLI flag overrides engine.resume
        cfg.setdefault("engine", {})["resume"] = args.resume
    for name in ("num_process", "concurrency_per_process"):
        value = getattr(args, name)
        if value is not None:
            if value < 1:
                ap.error(f"--{name.replace('_', '-')} must be positive")
            cfg.setdefault("engine", {})[name] = value
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")

    P = exp_paths(cfg, base)
    log(f"[pipeline] output={P['output']}")
    log(f"[pipeline] progress={'on' if cfg.get('progress', True) else 'off'}; "
        f"tools={'HTTP retrieval configured' if cfg.get('retrieval', {}).get('endpoint') else 'LLM simulated'}")
    if not args.dry_run:
        P["output"].mkdir(parents=True, exist_ok=True)

    # A repeated `all` command must not regenerate/reshuffle the prepared seeds
    # before checking completed sample IDs. run_generate validates compatibility.
    checkpoint = P["artifacts"] / "generate" / "samples.sqlite3"
    if args.stage == "all" and not args.dry_run and checkpoint.exists():
        log("[pipeline] generation checkpoint found; reusing prepared seeds")
        run_generate(cfg, base, P["seeds"], args.limit)
        return
    if args.stage in ("query_gen", "query_prep") and checkpoint.exists() and not args.dry_run:
        raise SystemExit("[pipeline] checkpoint exists; use a new exp_name to prepare different seeds")

    # Stage 0 (query_gen) is opt-in: explicit --stage query_gen, or "all" when a corpus
    # source (lancedb uri or chunks_path) is configured.
    _qg = cfg.get("query_gen", {})
    _has_source = _qg.get("lancedb", {}).get("uri") or _qg.get("chunks_path")
    if args.stage == "query_gen" or (args.stage == "all" and _has_source):
        if args.dry_run:
            cfg.setdefault("query_gen", {})["_dry_run"] = True
        run_query_gen(cfg, base, args.limit)            # writes query_gen.output; --limit caps it under `all`
        if args.stage == "query_gen" or args.dry_run:   # dry-run is diagnostics-only; never fall into generate
            return

    # `n_queries` is the single count knob: when query_gen feeds query_prep, it is
    # authoritative — query_prep dedups but must not silently re-cap below it.
    if _has_source:
        target = _qg.get("n_queries", 400)
        # Auto generation has already bounded queries.jsonl to the input count.
        # Keep all deduplicated queries without scanning the source again.
        target = None if target is None or str(target).strip().lower() == "auto" else int(target)
        if cfg.get("engine", {}).get("num_samples") is not None:
            target = int(cfg["engine"]["num_samples"])
        cfg.setdefault("query_prep", {}).setdefault("sample", {})["n_target"] = target

    seeds_path = P["seeds"]                              # --stage generate reads seeds from the exp folder
    if args.stage in ("query_prep", "all"):
        seeds_path = run_query_prep(cfg, base, args.limit)
    if args.stage in ("generate", "all"):
        if not seeds_path.exists():
            raise SystemExit(f"[pipeline] no seeds at {seeds_path}; run --stage query_prep first.")
        run_generate(cfg, base, seeds_path, args.limit)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("\n[pipeline] cancelled; saved samples retained. Re-run with --resume if_possible.")
        raise SystemExit(130)
