"""Per-sample persistence and process scheduling around the original DD pipeline."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import hashlib
import inspect
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import sqlite3
import traceback
import time
import uuid

from .progress import log, progress_bar


SAMPLE_ID = "__retrieval_sdg_sample_id"
EXECUTION_KEYS = {"resume", "artifact_path", "max_parallel_workers", "buffer_size",
                  "num_process", "concurrency_per_process", "num_samples",
                  "sample_max_attempts", "sample_retry_delay"}
_sink = None
_failure_sink = None
_concurrency = 1
_semaphore = None
_sample_max_attempts = 3
_sample_retry_delay = 1.0


class SampleGenerationError(RuntimeError):
    """An incomplete sample that may succeed when regenerated independently."""


def retryable_sample_error(exc):
    if isinstance(exc, SampleGenerationError):
        return True
    from openai import APIError
    if not isinstance(exc, APIError):
        return False
    status = getattr(exc, "status_code", None)
    # Connection/timeout/response-validation failures have no status. Persistent
    # authentication, model-name, and invalid-request errors must remain visible.
    return status is None or status in {408, 409, 422, 429} or status >= 500


def fingerprint(cfg):
    # Scheduling may change between attempts; generation settings may not.
    relevant = {k: cfg.get(k) for k in
                ("models", "providers", "tools", "retrieval", "persona", "engine",
                 "column_name", "metadata_fields")}
    relevant["engine"] = {k: v for k, v in (cfg.get("engine") or {}).items()
                          if k not in EXECUTION_KEYS}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def seed_id(line_number, line):
    """Stable ID for a zero-based physical seed line and its exact bytes."""
    return hashlib.sha256(str(line_number).encode() + b":" + line).hexdigest()


def seed_rows(path, limit=None):
    count = 0
    with Path(path).open("rb") as source:
        for line_number, line in enumerate(source):
            if not line.strip():
                continue
            if limit is not None and count >= limit:
                break
            row = json.loads(line)
            if not isinstance(row, dict) or SAMPLE_ID in row:
                raise ValueError(f"Invalid/reserved seed fields on line {line_number + 1}")
            sample_id = seed_id(line_number, line)
            yield sample_id, row
            count += 1


def export_row(rec, cfg):
    """Keep the original raw.jsonl schema and empty-conversation filtering."""
    eng = cfg.get("engine", {})
    src = rec.get(eng.get("column_name", cfg.get("column_name", "conversation_messages")))
    try:
        messages = json.loads(src) if isinstance(src, str) else src
    except (json.JSONDecodeError, TypeError):
        return None
    if not messages:
        return None
    row = {"messages": messages, "tools": cfg["tools"]}
    meta = eng.get("metadata_fields", cfg.get("metadata_fields", [
        "kind", "difficulty", "cluster_id", "hops_taken", "conversation_status",
        "trajectory_judgment", "retrieval_log"]))
    row.update({key: rec[key] for key in meta if key in rec})
    return row


class Checkpoint:
    """SQLite is authoritative; raw.jsonl is an immediately flushed export.

    Commit the result before appending raw. On restart, rebuild raw atomically
    from committed results, repairing even an interrupted write without duplicates.
    The internal seed ID is never added to the original output schema.
    """

    def __init__(self, directory, raw, cfg, seeds, resume="if_possible"):
        self.directory, self.raw = Path(directory), Path(raw)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "samples.sqlite3"
        self.lock = sqlite3.connect(self.directory / "writer-lock.sqlite3", timeout=0)
        try:
            self.lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            self.lock.close()
            raise RuntimeError("Another generation run is using this experiment") from exc
        self.db = None
        self.output = None
        try:
            if resume not in {"never", "if_possible", "always"}:
                raise ValueError(f"Invalid resume mode: {resume}")
            if resume == "always" and not self.path.exists():
                raise ValueError("No sample checkpoint to resume; use --resume if_possible")
            self.db = sqlite3.connect(self.path)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("CREATE TABLE IF NOT EXISTS metadata (value TEXT NOT NULL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS samples "
                            "(id TEXT PRIMARY KEY, payload TEXT)")
            with Path(seeds).open("rb") as source:
                digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            manifest = json.dumps({"version": 1, "config": fingerprint(cfg),
                                   "seeds": digest.hexdigest()}, sort_keys=True)
            previous = self.db.execute("SELECT value FROM metadata").fetchone()
            if previous:
                if resume == "never":
                    raise ValueError("Experiment already has a checkpoint; use a new exp_name or resume")
                if previous[0] != manifest:
                    raise ValueError("Seeds or generation config changed; use a new exp_name")
            else:
                if self.raw.exists() and self.raw.stat().st_size:
                    raise ValueError("Existing raw output has no sample checkpoint; use a new exp_name")
                self.db.execute("INSERT INTO metadata VALUES (?)", (manifest,))
                self.db.commit()
            self.done = {row[0] for row in self.db.execute("SELECT id FROM samples")}
            self.raw.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.raw.with_suffix(".jsonl.recover")
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                for (payload,) in self.db.execute(
                        "SELECT payload FROM samples WHERE payload IS NOT NULL ORDER BY rowid"):
                    output.write(payload + "\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.raw)
            self.output = self.raw.open("a", encoding="utf-8", newline="\n")
        except BaseException:
            self.close()
            raise

    def save(self, sample_id, row):
        if sample_id in self.done:
            return
        payload = json.dumps(row, ensure_ascii=False, default=str) if row is not None else None
        with self.db:
            self.db.execute("INSERT INTO samples VALUES (?, ?)", (sample_id, payload))
        self.done.add(sample_id)
        if payload is not None:
            self.output.write(payload + "\n")
            self.output.flush()
            os.fsync(self.output.fileno())

    def close(self):
        if self.output:
            self.output.close()
        if self.db:
            self.db.close()
        self.lock.close()


async def sample_slot():
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(_concurrency)
        # The original generator runs its sync conversation in asyncio.to_thread.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=_concurrency))
    return _semaphore


def publish_completed(result):
    if _sink is not None:
        _sink(result)


def publish_failure(data, exc, attempt, maximum, will_retry):
    if _failure_sink is not None:
        _failure_sink(data[SAMPLE_ID], {"error_type": type(exc).__name__, "error": str(exc),
            "attempt": attempt, "max_attempts": maximum, "will_retry": will_retry,
            "fatal": not retryable_sample_error(exc)})


def _publish_record(rec, cfg, events):
    row = export_row(rec, cfg)
    if cfg.get("engine", {}).get("num_samples") is not None and row is None:
        metadata = rec.get("conversation_metadata") or {}
        try:
            metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
        except (ValueError, TypeError):
            metadata = {}
        reason = metadata.get("reason", "unknown") if isinstance(metadata, dict) else "unknown"
        raise SampleGenerationError(f"Empty conversation in a fixed-size run (reason={reason}); "
                                    "sample remains unfinished for resume")
    events.put(("sample", rec[SAMPLE_ID], row))


def _configure_worker_logging(log_path):
    # A FileHandler owns a separate stream. A StreamHandler(sys.stderr) can
    # outlive temporary redirection when background request threads finish.
    # Keep this handler alive until logging.shutdown at process exit, after
    # Python has joined the worker's executor threads.
    logging.basicConfig(
        level=logging.INFO, force=True,
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8")],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _worker(cfg, seed_path, artifact_path, count, concurrency, events, index):
    global _sink, _failure_sink, _concurrency, _semaphore, _sample_max_attempts, _sample_retry_delay
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # parent owns cancellation
    try:
        worker_path = Path(artifact_path)
        worker_path.mkdir(parents=True, exist_ok=True)
        log_path = worker_path / "worker.log"
        events.put(("status", index, f"initializing {count} samples; log={log_path}"))
        with log_path.open("a", encoding="utf-8", buffering=1) as worker_log, \
                redirect_stdout(worker_log), redirect_stderr(worker_log):
            _configure_worker_logging(log_path)
            import data_designer.config as dd
            from data_designer.config.run_config import RunConfig, ResumeMode
            from data_designer.interface import DataDesigner
            from pipeline import build_config_builder, _build_model_clients
            from retrieval_sdg.core.llm import configure_direct_clients

            _concurrency, _semaphore = concurrency, None
            _sample_max_attempts = int(cfg.get("engine", {}).get("sample_max_attempts", 3))
            _sample_retry_delay = float(cfg.get("engine", {}).get("sample_retry_delay", 1.0))
            _sink = lambda rec: _publish_record(rec, cfg, events)
            _failure_sink = lambda sample_id, detail: events.put(("sample_error", sample_id,
                {**detail, "worker": index, "worker_log": str(log_path)}))
            configure_direct_clients(_build_model_clients(cfg))
            cb = build_config_builder(cfg, Path(seed_path), concurrency=concurrency)
            providers = [dd.ModelProvider(**p) for p in cfg.get("providers", [])]
            client_options = {"artifact_path": worker_path}
            if providers:
                client_options["model_providers"] = providers
            if "auto_configure_logging" in inspect.signature(DataDesigner).parameters:
                client_options["auto_configure_logging"] = False
            client = DataDesigner(**client_options)
            # Older DD versions always configure their own stream handler.
            # Reattach our independently owned file handler before requests run.
            _configure_worker_logging(log_path)
            options = {"non_inference_max_parallel_workers": concurrency,
                       "buffer_size": max(concurrency, int(cfg.get("engine", {}).get("buffer_size") or 100))}
            if "otel_metrics_port" in RunConfig.model_fields:
                options["otel_metrics_port"] = None  # workers cannot share the default listener port
            for key in ("display_tui", "progress_bar"):
                if key in RunConfig.model_fields:
                    options[key] = False  # the parent owns the tqdm display
                    break
            for key, value in (("max_in_flight_tasks", concurrency), ("max_concurrent_row_groups", 1)):
                if key in RunConfig.model_fields:
                    options[key] = value
            client.set_run_config(RunConfig(**options))
            events.put(("status", index, "generating conversations"))
            client.create(cb, num_records=count, dataset_name="retrieval_sdg", resume=ResumeMode.NEVER)
        events.put(("finished", index, None))
    except BaseException:
        events.put(("error", index, traceback.format_exc()))
    finally:
        _sink = None
        _failure_sink = None
        events.close()
        events.join_thread()


@contextmanager
def _running_workers(processes):
    started = []
    try:
        for process in processes:
            process.start()
            started.append(process)
        yield
    finally:
        for process in started:
            if process.is_alive():
                process.terminate()
        for process in started:
            process.join()


def run_incremental(cfg, seed_path, raw_path, artifact_path, limit=None):
    eng = cfg.get("engine", {})
    enabled = bool(cfg.get("progress", True))
    num_process = int(eng.get("num_process", 1))
    concurrency = int(eng.get("concurrency_per_process", eng.get("max_parallel_workers", 4)))
    if int(eng.get("sample_max_attempts", 3)) < 1 or float(eng.get("sample_retry_delay", 1.0)) < 0:
        raise ValueError("sample_max_attempts must be positive and sample_retry_delay must be non-negative")
    if num_process < 1 or concurrency < 1 or (limit is not None and limit < 1):
        raise ValueError("num_process, concurrency_per_process, and limit must be positive")
    requested = eng.get("num_samples")
    if requested is not None:
        requested = int(requested)
        if requested < 1:
            raise ValueError("engine.num_samples must be positive")
        limit = min(requested, limit) if limit is not None else requested
        log(f"[generate] verifying {limit} prepared seeds before generation")
        with progress_bar(seed_rows(seed_path, limit), total=limit, desc="Verify seed count",
                          unit="sample", enabled=enabled) as checking:
            available = sum(1 for _ in checking)
        if available < limit:
            raise ValueError(f"Only {available}/{limit} prepared seeds available; prepare more questions "
                             "before starting generation")
    artifact_path = Path(artifact_path)
    log(f"[generate] checking sample checkpoints; seeds={seed_path}")
    with ExitStack() as stack:
        checkpoint = Checkpoint(artifact_path, raw_path, cfg, seed_path,
                                str(eng.get("resume", "if_possible")).lower())
        stack.callback(checkpoint.close)
        if requested is not None:
            # Empty results from a prior non-fixed run cannot satisfy a requested
            # count. They have no raw row, so retry their seeds on this run.
            empty_ids = {row[0] for row in checkpoint.db.execute(
                "SELECT id FROM samples WHERE payload IS NULL")}
            if empty_ids:
                with checkpoint.db:
                    checkpoint.db.execute("DELETE FROM samples WHERE payload IS NULL")
                checkpoint.done.difference_update(empty_ids)
        attempt = artifact_path / ("attempt-" + uuid.uuid4().hex)
        attempt.mkdir()
        failures_path = artifact_path / "failures.jsonl"
        failure_output = stack.enter_context(failures_path.open("a", encoding="utf-8", buffering=1))
        files = [stack.enter_context((attempt / f"seeds-{i}.jsonl").open("w", encoding="utf-8"))
                 for i in range(num_process)]
        counts = [0] * num_process
        selected, pending = set(), set()
        with progress_bar(desc="Read seed JSONL", unit="sample", enabled=enabled) as loading:
            for sample_id, row in seed_rows(seed_path, limit):
                selected.add(sample_id)
                loading.update()
                if sample_id in checkpoint.done:
                    continue
                index = len(pending) % num_process
                row[SAMPLE_ID] = sample_id
                files[index].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[index] += 1
                pending.add(sample_id)
            if enabled:
                loading.total = len(selected)
                loading.refresh()
        for output in files:
            output.close()
        log(f"[generate] {len(selected) - len(pending)}/{len(selected)} already complete; "
            f"{len(pending)} pending, processes={num_process}, concurrency/process={concurrency}")
        bar = stack.enter_context(progress_bar(
            total=len(selected), initial=len(selected) - len(pending), desc="Conversations completed",
            unit="sample", enabled=enabled))
        if not pending:
            log("[generate] all selected samples are already checkpointed")
            return Path(raw_path)
        context = mp.get_context("spawn")
        events = context.Queue(maxsize=max(2, num_process * concurrency * 2))
        processes = {i: context.Process(target=_worker, args=(
            cfg, str(attempt / f"seeds-{i}.jsonl"), str(attempt / f"worker-{i}"),
            count, concurrency, events, i)) for i, count in enumerate(counts) if count}
        errors, finished, failed_ids = [], set(), set()
        failure_count = 0
        last_update = time.monotonic()
        try:
            with _running_workers(processes.values()):
                while len(finished) < len(processes):
                    try:
                        kind, key, value = events.get(timeout=0.2)
                    except Empty:
                        crashed = [i for i, proc in processes.items()
                                   if i not in finished and proc.exitcode is not None]
                        if crashed:
                            raise RuntimeError(f"Generation workers exited unexpectedly: {crashed}; rerun to resume")
                        if enabled and time.monotonic() - last_update >= 5:
                            bar.set_postfix_str(f"pending={len(pending)}, failed={len(failed_ids)}, "
                                                f"workers={len(processes) - len(finished)}")
                            last_update = time.monotonic()
                        continue
                    if kind == "sample":
                        if key not in selected:
                            raise RuntimeError(f"Unexpected sample ID: {key}")
                        fresh = key in pending
                        checkpoint.save(key, value)
                        pending.discard(key)
                        failed_ids.discard(key)
                        if fresh:
                            bar.update()
                    elif kind == "sample_error":
                        if key not in selected:
                            raise RuntimeError(f"Unexpected failed sample ID: {key}")
                        failure_count += 1
                        if not value["will_retry"]:
                            failed_ids.add(key)
                        failure_output.write(json.dumps({"sample_id": key, "run_attempt": attempt.name,
                            **value}, ensure_ascii=False) + "\n")
                        if failure_count <= 10 or failure_count % 100 == 0 or value["fatal"]:
                            state = "retrying" if value["will_retry"] else "left unfinished"
                            log(f"[generate] sample {key}: {value['error_type']}: {value['error'][:500]} "
                                f"(attempt {value['attempt']}/{value['max_attempts']}, {state}); "
                                f"details={failures_path}")
                    elif kind == "status":
                        log(f"[generate] worker {key}: {value}")
                    else:
                        finished.add(key)
                        if kind == "error":
                            errors.append(value)
                            reason = str(value).strip().splitlines()[-1]
                            log(f"[generate] worker {key} failed: {reason}; saved samples retained")
                # A terminal event follows all sample events from that worker.
                for process in processes.values():
                    process.join(timeout=5)
        finally:
            events.close()
            events.join_thread()
        missing = pending
        if errors or missing:
            raise RuntimeError(f"{len(missing)} samples unfinished; rerun to resume. "
                               f"Per-sample failures: {failures_path}\n" + "\n".join(errors))
        log(f"[generate] completed -> {raw_path}")
        return Path(raw_path)
