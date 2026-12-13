"""Exercise the real DD plugin with local model/retrieval endpoints only."""

import _thread
import asyncio
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("data_designer")

from retrieval_sdg import execution
from retrieval_sdg.conversation.generator import ConversationSimulatorGenerator
from retrieval_sdg.conversation.incremental_generator import IncrementalConversationSimulatorGenerator


def test_async_concurrency_and_completion_order(monkeypatch):
    active, peak = 0, 0
    completed = []
    lock = threading.Lock()

    def original_generate(self, data):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.15 if data["id"] == 0 else 0.01)
        with lock:
            active -= 1
        return data

    monkeypatch.setattr(ConversationSimulatorGenerator, "generate", original_generate)
    monkeypatch.setattr(execution, "_sink", completed.append)
    monkeypatch.setattr(execution, "_concurrency", 2)
    monkeypatch.setattr(execution, "_semaphore", None)
    generator = object.__new__(IncrementalConversationSimulatorGenerator)

    async def run():
        return await asyncio.gather(*(generator.agenerate({"id": i}) for i in range(6)))

    result = asyncio.run(run())
    assert peak == 2
    assert completed[0]["id"] == 1
    assert len(completed) == len(result) == 6


@pytest.mark.parametrize("strict", [False, True])
def test_real_dd_cancel_resume_and_multiprocess_concurrency(tmp_path_factory, strict):
    # DD's Parquet filenames are long; keep the test root short on Windows.
    tmp_path = tmp_path_factory.mktemp("dd")
    state_lock = threading.Lock()
    release = threading.Event()
    initial_requests = Counter()
    active, peak = 0, 0
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            nonlocal active, peak
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/retrieve":
                response = {"chunks": [{"id": "evidence", "text": "Original retrieval evidence.", "doc_id": "doc"}]}
            else:
                query = next(m["content"] for m in body["messages"] if m["role"] == "user")
                has_tool = any(m["role"] == "tool" for m in body["messages"])
                if not has_tool:
                    with state_lock:
                        initial_requests[query] += 1
                        requests.append(body)
                        active += 1
                        peak = max(peak, active)
                    if query.startswith("slow"):
                        release.wait(90)
                    else:
                        time.sleep(0.3)
                    with state_lock:
                        active -= 1
                if not has_tool or body.get("tool_choice") == "required":
                    message = {"role": "assistant", "content": "", "tool_calls": [{
                        "id": f"call_search_{sum(m['role'] == 'tool' for m in body['messages'])}",
                        "type": "function", "function": {
                            "name": "search", "arguments": json.dumps({"query": query})}}]}
                else:
                    message = {"role": "assistant", "content": "Answer from [evidence]."}
                response = {"id": "local", "object": "chat.completion", "created": 0, "model": "mock",
                            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            encoded = json.dumps(response).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    tools = [{"type": "function", "function": {"name": "search", "description": "Search",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                             "required": ["query"]}}}]
    cfg = {
        "exp_root": str(tmp_path), "exp_name": "experiment",
        "query_gen": {"chunks_path": "must-not-be-read-on-resume.jsonl", "n_queries": "auto"},
        "tools": tools,
        "providers": [{"name": "local", "endpoint": endpoint + "/v1", "api_key": "LOCAL_TEST_KEY"}],
        "models": [{"alias": alias, "model": "mock", "provider": "local",
                    "inference_parameters": {"temperature": 0.1, "max_tokens": 100}}
                   for alias in ("assistant_model", "user_model", "aux_response_model", "judge_model")],
        "persona": {"enabled": False},
        "retrieval": {"endpoint": endpoint + "/retrieve", "tools": ["search"],
                      "field_map": {"results_path": "chunks"}},
        "engine": {"resume": "if_possible", "num_process": 2, "concurrency_per_process": 2,
                   "min_turns": 1, "max_turns": 1, "min_hops": 1, "max_steps": 2,
                   "force_first_tool": True, "persona_voice": False, "gate_query": False,
                   "inline_judge": False, "buffer_size": 4},
    }
    if strict:
        cfg["engine"].update(strict_min_hops=True, min_hops=3, max_steps=5,
                              allow_clarify=False, num_samples=4)
    from pipeline import exp_paths
    paths = exp_paths(cfg, tmp_path)
    seeds, raw, artifacts = paths["seeds"], paths["raw"], paths["artifacts"] / "generate"
    seeds.parent.mkdir(parents=True)
    with seeds.open("w", encoding="utf-8") as output:
        for query in ("fast-a", "fast-b", "slow-a", "slow-b"):
            output.write(json.dumps({"query": query, "kind": "factual", "tools": json.dumps(tools)}) + "\n")
    observed = threading.Event()
    stop_watcher = threading.Event()

    def cancel_after_saved():
        deadline = time.monotonic() + 75
        while not stop_watcher.wait(0.05):
            if raw.exists() and len(raw.read_text(encoding="utf-8").splitlines()) >= 2:
                observed.set()
                _thread.interrupt_main()
                return
            if time.monotonic() > deadline:
                _thread.interrupt_main()
                return

    watcher = threading.Thread(target=cancel_after_saved, daemon=True)
    watcher.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            execution.run_incremental(cfg, seeds, raw, artifacts)
        assert observed.is_set(), "Fast conversations must save while slow ones are still running"
        assert len(raw.read_text(encoding="utf-8").splitlines()) == 2
        assert 3 <= peak <= 4
        release.set()
        deadline = time.monotonic() + 5
        while active and time.monotonic() < deadline:
            time.sleep(0.02)
        peak = 0
        cfg["engine"].update(num_process=1, concurrency_per_process=1, buffer_size=2)
        execution.run_incremental(cfg, seeds, raw, artifacts)
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 4
        assert len({next(m["content"] for m in row["messages"] if m["role"] == "user") for row in rows}) == 4
        assert initial_requests["fast-a"] == initial_requests["fast-b"] == 1
        assert peak == 1
        assert all(row["tools"] == tools and row["hops_taken"] == (3 if strict else 1) for row in rows)
        assert all(sum(m["role"] == "user" for m in row["messages"]) == 1 for row in rows)
        assert all(any(m["role"] == "tool" for m in row["messages"]) for row in rows)
        assert all("max_parallel_requests" not in request for request in requests)
        assert all("enable_thinking" not in request for request in requests)
        before = initial_requests.copy()
        execution.run_incremental(cfg, seeds, raw, artifacts, limit=2)
        execution.run_incremental(cfg, seeds, raw, artifacts)
        assert initial_requests == before
        assert len(raw.read_text(encoding="utf-8").splitlines()) == 4
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(cfg), encoding="utf-8")
        cli = subprocess.run([
            sys.executable, str(Path(__file__).resolve().parents[1] / "pipeline.py"),
            "--config", str(config_path), "--stage", "all", "--num-process", "2",
            "--concurrency-per-process", "3"], capture_output=True, encoding="utf-8", timeout=30,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert cli.returncode == 0, cli.stdout + cli.stderr
        assert "reusing prepared seeds" in cli.stderr
        assert "4/4" in cli.stderr
        worker_logs = list(artifacts.glob("attempt-*/worker-*/worker.log"))
        assert worker_logs
        log_messages = [path.read_text(encoding="utf-8") for path in worker_logs]
        assert all("--- Logging error ---" not in message for message in log_messages)
        assert all("OpenTelemetry metrics are unavailable" not in message for message in log_messages)
        assert any("HTTP Request: POST" in message for message in log_messages)
        assert initial_requests == before
        assert len(raw.read_text(encoding="utf-8").splitlines()) == 4
    finally:
        stop_watcher.set()
        watcher.join(timeout=1)
        release.set()
        server.shutdown()
        server.server_close()


def test_real_dd_empty_samples_are_isolated_retried_and_resumable(tmp_path_factory):
    root = tmp_path_factory.mktemp("retry")
    state = {"empty": True}
    openings = Counter()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/retrieve":
                response = {"chunks": [{"id": "evidence", "text": "Supporting evidence", "doc_id": "doc"}]}
            else:
                query = next(m["content"] for m in body["messages"] if m["role"] == "user")
                if not any(m["role"] == "tool" for m in body["messages"]):
                    with lock:
                        openings[query] += 1
                message = {"role": "assistant", "content": "Grounded final answer"}
                if body.get("tool_choice") == "required":
                    message = {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call", "type": "function", "function": {
                            "name": "search", "arguments": json.dumps({"query": query})}}]}
                elif state["empty"] and query.startswith("bad-"):
                    message = {"role": "assistant", "content": ""}
                response = {"id": "local", "object": "chat.completion", "created": 0, "model": "mock",
                            "choices": [{"index": 0, "message": message,
                                         "finish_reason": "length" if not message["content"] and
                                         not message.get("tool_calls") else "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 10, "total_tokens": 11}}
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
    tools = [{"function": {"name": "search", "parameters": {"type": "object",
              "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
    cfg = {"progress": True, "tools": tools, "persona": {"enabled": False},
           "providers": [{"name": "local", "endpoint": endpoint + "/v1"}],
           "models": [{"alias": alias, "provider": "local", "model": "mock",
                       "inference_parameters": {"max_tokens": 100}}
                      for alias in ("assistant_model", "user_model", "aux_response_model", "judge_model")],
           "retrieval": {"endpoint": endpoint + "/retrieve", "tools": ["search"],
                         "field_map": {"results_path": "chunks"}},
           "engine": {"num_samples": 14, "num_process": 1, "concurrency_per_process": 2,
                      "buffer_size": 4, "min_turns": 1, "max_turns": 1, "min_hops": 3, "max_steps": 5,
                      "strict_min_hops": True, "allow_clarify": False, "persona_voice": False,
                      "force_first_tool": True, "gate_query": False, "inline_judge": False}}
    seeds, raw, directory = root / "seeds.jsonl", root / "raw.jsonl", root / "g"
    queries = [f"bad-{index}" for index in range(12)] + ["fast-a", "fast-b"]
    seeds.write_text("".join(json.dumps({"query": query, "kind": "multi_hop", "tools": json.dumps(tools)})
                             + "\n" for query in queries), encoding="utf-8")
    seed_ids = [sample_id for sample_id, _ in execution.seed_rows(seeds)]
    # Existing checkpoints created before the new execution settings remain valid.
    checkpoint = execution.Checkpoint(directory, raw, cfg, seeds)
    checkpoint.save(seed_ids[-2], {"messages": [{"role": "user", "content": "fast-a"},
                                              {"role": "assistant", "content": "Previously saved"}],
                                  "tools": tools, "hops_taken": 3})
    checkpoint.close()
    cfg["engine"].update(sample_max_attempts=2, sample_retry_delay=0)
    try:
        with pytest.raises(RuntimeError, match="12 samples unfinished"):
            execution.run_incremental(cfg, seeds, raw, directory)
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 2 and all(row["messages"] for row in rows)
        assert openings["fast-a"] == 0 and openings["fast-b"] == 1
        assert all(openings[query] == 2 for query in queries[:12])
        failures = [json.loads(line) for line in (directory / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(failures) == 24
        assert {entry["sample_id"] for entry in failures} == set(seed_ids[:12])
        assert all(entry["error_type"] == "SampleGenerationError" and not entry["fatal"] for entry in failures)
        assert sum(not entry["will_retry"] for entry in failures) == 12
        log_text = "\n".join(path.read_text(encoding="utf-8") for path in directory.glob("attempt-*/worker-*/worker.log"))
        assert "Early shutdown triggered" not in log_text
        assert "Empty model response:" in log_text and "finish_reason=length" in log_text
        assert "OpenTelemetry metrics are unavailable" not in log_text
        assert "--- Logging error ---" not in log_text

        # Once the model produces final answers, resume only the twelve failed
        # seeds. The two already saved results are never generated again.
        state["empty"] = False
        cfg["engine"]["sample_max_attempts"] = 1
        execution.run_incremental(cfg, seeds, raw, directory)
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 14 and all(row["hops_taken"] == 3 for row in rows)
        assert openings["fast-a"] == 0 and openings["fast-b"] == 1
        assert all(openings[query] == 3 for query in queries[:12])
        assert len({next(m["content"] for m in row["messages"] if m["role"] == "user") for row in rows}) == 14
    finally:
        server.shutdown()
        server.server_close()
