"""Recover raw -> seed -> query links from existing generation checkpoints."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid

from .execution import SAMPLE_ID, seed_id
from .progress import progress_bar


def export_sample_map(experiment, output=None, *, query_field="query", progress=True):
    """Write one mapping per raw row, using one-based physical JSONL line numbers.

    The generator's writer lock prevents races with appends or raw recovery.
    Inputs are verified against the checkpoint before publishing the sidecar.
    Duplicate question text produces multiple candidate query line numbers.
    """
    experiment = Path(experiment).resolve()
    seeds = experiment / "output/seeds.jsonl"
    queries = experiment / "output/queries.jsonl"
    raw = experiment / "output/raw.jsonl"
    directory = experiment / "artifacts/generate"
    database, lock_path = directory / "samples.sqlite3", directory / "writer-lock.sqlite3"
    output = Path(output).resolve() if output is not None else experiment / "output/sample_map.jsonl"
    inputs = (seeds, queries, raw, database, lock_path)
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("Mapping output must be separate from the experiment's input/checkpoint files")
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"Required mapping input not found: {path}")

    # mode=rw opens the existing lock database without creating one. No data is
    # written; the lock is shared with the original generation implementation.
    with closing(sqlite3.connect(lock_path.as_uri() + "?mode=rw", uri=True, timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError("Generation is running; stop it or wait for completion before mapping") from exc
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            manifest = json.loads(db.execute("SELECT value FROM metadata").fetchone()[0])
            seed_index, digest = {}, hashlib.sha256()
            with seeds.open("rb") as source:
                for line_number, line in enumerate(progress_bar(
                        source, desc="Index prepared seeds", unit="line", enabled=progress)):
                    digest.update(line)
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or SAMPLE_ID in row:
                        raise ValueError(f"Invalid/reserved seed fields on line {line_number + 1}")
                    seed_index[seed_id(line_number, line)] = (line_number + 1, str(row.get("query", "")))
            if digest.hexdigest() != manifest["seeds"]:
                raise ValueError("Seeds changed since generation; restore the original seeds.jsonl")

            query_index = defaultdict(list)
            with queries.open(encoding="utf-8") as source:
                for line_number, line in enumerate(progress_bar(
                        source, desc="Index source queries", unit="line", enabled=progress), 1):
                    if line.strip():
                        row = json.loads(line)
                        text = row.get(query_field, "") if isinstance(row, dict) else row
                        query_index[str(text)].append(line_number)

            count = 0
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + "." + uuid.uuid4().hex + ".tmp")
            mismatch = "raw.jsonl does not match its checkpoint; resume generation to repair it before mapping"
            try:
                cursor = iter(db.execute("SELECT id, payload FROM samples "
                                         "WHERE payload IS NOT NULL ORDER BY rowid"))
                with raw.open(encoding="utf-8") as source, \
                        temporary.open("w", encoding="utf-8", newline="\n") as target:
                    for raw_line, line in enumerate(progress_bar(
                            source, desc="Map saved conversations", unit="sample", enabled=progress), 1):
                        saved = next(cursor, None)
                        if saved is None:
                            raise ValueError(mismatch)
                        sample_id, payload = saved
                        try:
                            matches = json.loads(line) == json.loads(payload)
                        except json.JSONDecodeError:
                            matches = False
                        if not matches:
                            raise ValueError(mismatch)
                        if sample_id not in seed_index:
                            raise ValueError(f"Checkpoint sample has no matching seed: {sample_id}")
                        seed_line, query = seed_index[sample_id]
                        query_lines = query_index.get(query)
                        if not query_lines:
                            raise ValueError(f"Seed line {seed_line} has no matching question in queries.jsonl")
                        target.write(json.dumps({"raw_line": raw_line, "sample_id": sample_id,
                            "seed_line": seed_line, "query_lines": query_lines, "query": query},
                            ensure_ascii=False) + "\n")
                        count += 1
                    if next(cursor, None) is not None:
                        raise ValueError(mismatch)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)
    return output, count
