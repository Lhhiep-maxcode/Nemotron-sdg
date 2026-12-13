import json
from pathlib import Path
import subprocess
import sys

import pytest

from retrieval_sdg.execution import Checkpoint, seed_rows
from retrieval_sdg.provenance import export_sample_map


@pytest.fixture
def saved_run(tmp_path):
    experiment = tmp_path / "experiment"
    output = experiment / "output"
    output.mkdir(parents=True)
    seeds, raw, queries = (output / name for name in ("seeds.jsonl", "raw.jsonl", "queries.jsonl"))
    queries.write_text('{"query":"Repeated question"}\n\n{"query":"Other question"}\n'
                       '{"query":"Repeated question"}\n', encoding="utf-8")
    seeds.write_bytes(b'{"query":"Other question"}\r\n\r\n'
                      b'{"query":"Repeated question"}\r\n{"query":"Repeated question"}\r\n')
    cfg = {"tools": [], "engine": {"min_turns": 1}}
    ids = [sample_id for sample_id, _ in seed_rows(seeds)]
    directory = experiment / "artifacts/generate"
    checkpoint = Checkpoint(directory, raw, cfg, seeds)
    # Identical raw payloads and a voiced opening cannot disambiguate seeds by
    # matching messages; the checkpoint IDs must supply the exact association.
    payload = {"messages": [{"role": "user", "content": "Reworded by persona"}], "tools": []}
    checkpoint.save(ids[2], payload)
    checkpoint.save(ids[0], payload)
    checkpoint.save(ids[1], None)
    checkpoint.close()
    return experiment, cfg, ids


def test_map_existing_raw_in_completion_order_with_duplicates_and_skips(saved_run):
    experiment, _, ids = saved_run
    before = {path: path.read_bytes() for path in (experiment / "output").iterdir()}
    output, count = export_sample_map(experiment, progress=False)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == 2
    assert rows == [
        {"raw_line": 1, "sample_id": ids[2], "seed_line": 4,
         "query_lines": [1, 4], "query": "Repeated question"},
        {"raw_line": 2, "sample_id": ids[0], "seed_line": 1,
         "query_lines": [3], "query": "Other question"},
    ]
    assert all(path.read_bytes() == data for path, data in before.items())
    assert export_sample_map(experiment, progress=False) == (output, 2)


def test_mapping_refuses_active_generation_and_changed_seeds(saved_run):
    experiment, cfg, _ = saved_run
    seeds, raw = experiment / "output/seeds.jsonl", experiment / "output/raw.jsonl"
    checkpoint = Checkpoint(experiment / "artifacts/generate", raw, cfg, seeds)
    try:
        with pytest.raises(ValueError, match="Generation is running"):
            export_sample_map(experiment, progress=False)
    finally:
        checkpoint.close()
    with seeds.open("ab") as target:
        target.write(b'{"query":"New question"}\n')
    with pytest.raises(ValueError, match="Seeds changed"):
        export_sample_map(experiment, progress=False)
    assert not (experiment / "output/sample_map.jsonl").exists()


@pytest.mark.parametrize("change", ["partial", "extra", "missing", "reordered", "no_query"])
def test_mapping_does_not_publish_inaccurate_links_or_clobber_prior_output(saved_run, change):
    experiment, _, _ = saved_run
    output, _ = export_sample_map(experiment, progress=False)
    before = output.read_bytes()
    raw = experiment / "output/raw.jsonl"
    rows = raw.read_text(encoding="utf-8").splitlines()
    if change == "partial":
        raw.write_text(rows[0] + '\n{"partial":', encoding="utf-8")
    elif change == "extra":
        raw.write_text("\n".join(rows + [rows[0]]) + "\n", encoding="utf-8")
    elif change == "missing":
        raw.write_text(rows[0] + "\n", encoding="utf-8")
    elif change == "reordered":
        # Different content simulates a raw file from another/reordered export.
        raw.write_text('{"messages":["other"]}\n' + rows[1] + "\n", encoding="utf-8")
    else:
        (experiment / "output/queries.jsonl").write_text('{"query":"Unknown"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="match"):
        export_sample_map(experiment, progress=False)
    assert output.read_bytes() == before
    assert not list(output.parent.glob("sample_map.jsonl.*.tmp"))


def test_mapping_requires_checkpoint_and_separate_output(saved_run):
    experiment, _, _ = saved_run
    with pytest.raises(ValueError, match="separate"):
        export_sample_map(experiment, experiment / "output/queries.jsonl", progress=False)
    (experiment / "artifacts/generate/samples.sqlite3").unlink()
    with pytest.raises(ValueError, match="Required mapping input"):
        export_sample_map(experiment, progress=False)


def test_mapping_cli_uses_config_experiment_and_query_field(saved_run, tmp_path):
    experiment, _, _ = saved_run
    queries = experiment / "output/queries.jsonl"
    queries.write_text(queries.read_text(encoding="utf-8").replace('"query":', '"question":'), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"exp_root": ".", "exp_name": experiment.name,
                                  "query_prep": {"query_field": "question"}}), encoding="utf-8")
    cli = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "map_samples.py"),
                          "--config", str(config), "--no-progress"], capture_output=True, text=True, timeout=15)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    assert "mapped 2 raw samples" in cli.stderr
    assert len((experiment / "output/sample_map.jsonl").read_text(encoding="utf-8").splitlines()) == 2
