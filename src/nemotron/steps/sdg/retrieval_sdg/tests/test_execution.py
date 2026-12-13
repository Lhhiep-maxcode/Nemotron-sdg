import copy
import json
import os
from pathlib import Path
import pytest

from retrieval_sdg import execution
from retrieval_sdg.execution import Checkpoint, SAMPLE_ID, export_row, fingerprint, seed_rows


@pytest.fixture
def setup_run(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text('{"query":"same"}\n{"query":"same"}\n', encoding="utf-8")
    return {"tools": [], "engine": {"min_turns": 3}}, seeds, tmp_path / "raw.jsonl", tmp_path / "checkpoints"


def test_stable_unique_seed_ids(setup_run):
    _, seeds, _, _ = setup_run
    rows = list(seed_rows(seeds))
    assert rows == list(seed_rows(seeds))
    assert rows[0][0] != rows[1][0]
    assert list(seed_rows(seeds, 1)) == rows[:1]
    seeds.write_text(json.dumps({SAMPLE_ID: "reserved"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved"):
        list(seed_rows(seeds))


def test_recover_committed_results_and_skip_duplicates(setup_run):
    cfg, seeds, raw, directory = setup_run
    checkpoint = Checkpoint(directory, raw, cfg, seeds)
    checkpoint.save("first", {"messages": [{"content": "Tiếng Việt"}]})
    assert json.loads(raw.read_text(encoding="utf-8"))["messages"][0]["content"] == "Tiếng Việt"
    checkpoint.save("skip", None)
    # Simulate a kill after DB commit but before raw append.
    with checkpoint.db:
        checkpoint.db.execute("INSERT INTO samples VALUES (?, ?)", ("second", '{"messages": [2]}'))
    checkpoint.close()
    with raw.open("a", encoding="utf-8") as output:
        output.write('{"partial":')
    checkpoint = Checkpoint(directory, raw, cfg, seeds, "always")
    try:
        assert checkpoint.done == {"first", "second", "skip"}
        checkpoint.save("first", {"messages": ["duplicate"]})
        assert len(raw.read_text(encoding="utf-8").splitlines()) == 2
        assert json.loads(raw.read_text(encoding="utf-8").splitlines()[1]) == {"messages": [2]}
    finally:
        checkpoint.close()


def test_resume_compatibility_and_writer_lock(setup_run):
    cfg, seeds, raw, directory = setup_run
    checkpoint = Checkpoint(directory, raw, cfg, seeds)
    with pytest.raises(RuntimeError, match="Another generation"):
        Checkpoint(directory, raw, cfg, seeds)
    checkpoint.close()
    scheduling = copy.deepcopy(cfg)
    scheduling["engine"].update(num_process=7, concurrency_per_process=20, buffer_size=500, resume="always",
                               sample_max_attempts=5, sample_retry_delay=0)
    assert fingerprint(scheduling) == fingerprint(cfg)
    checkpoint = Checkpoint(directory, raw, scheduling, seeds, "always")
    checkpoint.close()
    changed = copy.deepcopy(cfg)
    changed["engine"]["min_turns"] = 4
    with pytest.raises(ValueError, match="config changed"):
        Checkpoint(directory, raw, changed, seeds)
    with pytest.raises(ValueError, match="already has"):
        Checkpoint(directory, raw, cfg, seeds, "never")
    seeds.write_text('{"query":"different"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Seeds"):
        Checkpoint(directory, raw, cfg, seeds)


def test_refuse_untracked_raw_and_missing_checkpoint(setup_run):
    cfg, seeds, raw, directory = setup_run
    with pytest.raises(ValueError, match="No sample checkpoint"):
        Checkpoint(directory, raw, cfg, seeds, "always")
    raw.write_text('{"messages": [1]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no sample checkpoint"):
        Checkpoint(directory, raw, cfg, seeds)
    assert json.loads(raw.read_text())["messages"] == [1]


def test_export_preserves_original_schema():
    cfg = {"tools": [{"function": {"name": "search"}}],
           "engine": {"metadata_fields": ["hops_taken", "cluster_id"]}}
    rec = {"conversation_messages": '[{"role":"assistant","content":"ok"}]',
           "hops_taken": 2, "cluster_id": "c001", SAMPLE_ID: "internal", "extra": 9}
    row = export_row(rec, cfg)
    assert set(row) == {"messages", "tools", "hops_taken", "cluster_id"}
    assert row["tools"] == cfg["tools"]
    rec["conversation_messages"] = "[]"
    assert export_row(rec, cfg) is None
    rec["conversation_messages"] = "bad json"
    assert export_row(rec, cfg) is None


def _fallible_worker(cfg, seed_path, artifact_path, count, concurrency, events, index):
    for row in map(json.loads, Path(seed_path).read_text(encoding="utf-8").splitlines()):
        if row["query"] == "retry" and cfg.get("failure"):
            if cfg["failure"] == "crash":
                events.close()
                events.join_thread()
                os._exit(3)
            events.put(("error", index, "test worker failure"))
            break
        events.put(("sample", row[SAMPLE_ID], {"messages": [row["query"]], "tools": []}))
    else:
        events.put(("finished", index, None))
    events.close()
    events.join_thread()


@pytest.mark.parametrize("failure", ["error", "crash"])
def test_failed_workers_leave_completed_samples_resumable(setup_run, monkeypatch, failure, capsys):
    cfg, seeds, raw, directory = setup_run
    seeds.write_text('{"query":"fast"}\n{"query":"retry"}\n', encoding="utf-8")
    cfg.update(failure=failure)
    cfg["engine"].update(num_process=1, concurrency_per_process=1)
    monkeypatch.setattr(execution, "_worker", _fallible_worker)
    with pytest.raises(RuntimeError, match="resume"):
        execution.run_incremental(cfg, seeds, raw, directory)
    assert len(raw.read_text(encoding="utf-8").splitlines()) == 1
    assert "1/2" in capsys.readouterr().err
    cfg.pop("failure")
    execution.run_incremental(cfg, seeds, raw, directory)
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"messages": ["fast"], "tools": []}, {"messages": ["retry"], "tools": []}]
    progress = capsys.readouterr().err
    assert "Conversations completed" in progress and "2/2" in progress


def test_fixed_count_retries_previous_empty_checkpoints(setup_run, monkeypatch):
    cfg, seeds, raw, directory = setup_run
    cfg["engine"].update(num_samples=2, num_process=1, concurrency_per_process=1)
    checkpoint = Checkpoint(directory, raw, cfg, seeds)
    checkpoint.save(next(seed_rows(seeds))[0], None)
    checkpoint.close()
    monkeypatch.setattr(execution, "_worker", _fallible_worker)
    execution.run_incremental(cfg, seeds, raw, directory)
    assert len(raw.read_text(encoding="utf-8").splitlines()) == 2


def test_fixed_count_caps_work_to_requested_number(setup_run, monkeypatch):
    cfg, seeds, raw, directory = setup_run
    seeds.write_text('{"query":"first"}\n{"query":"second"}\n{"query":"third"}\n', encoding="utf-8")
    cfg["progress"] = False
    cfg["engine"].update(num_samples=2, num_process=1, concurrency_per_process=1)
    monkeypatch.setattr(execution, "_worker", _fallible_worker)
    execution.run_incremental(cfg, seeds, raw, directory)
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    assert [row["messages"] for row in rows] == [["first"], ["second"]]
