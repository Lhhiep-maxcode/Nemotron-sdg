"""Durable preparation caches and completion-order query checkpoints."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid

from .corpus import Chunk
from .sampler import ClusteredPool
from ..progress import log, progress_bar


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def embedding_signature(cfg):
    cfg = cfg or {}
    return signature({key: cfg.get(key) for key in
                      ("backend", "endpoint", "model", "input_type", "cache_revision")})


def source_signature(source, chunks_path, lancedb_cfg, field_map, pool_size, coarse_cfg, seed):
    identity = {"source": source, "field_map": field_map, "pool_size": pool_size,
                "coarse": coarse_cfg, "seed": seed, "version": 1}
    if source == "jsonl":
        path = Path(chunks_path).resolve()
        info = path.stat()
        identity.update(path=str(path), size=info.st_size, mtime_ns=info.st_mtime_ns)
    else:
        identity["lancedb"] = lancedb_cfg
    return signature(identity)


def atomic_write(path, write, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": "\n"}
    try:
        with temporary.open(mode, **options) as output:
            write(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class PoolCache:
    def __init__(self, directory, source_key, progress=False):
        self.directory = Path(directory) / ("pool-" + source_key[:20])
        self.source_key = source_key
        self.progress = progress

    def load_sources(self):
        metadata = self.directory / "sources.json"
        if not metadata.exists():
            return None
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if info["signature"] != self.source_key:
            raise ValueError("Source cache signature mismatch")
        with (self.directory / "sources.jsonl").open(encoding="utf-8") as source:
            chunks = [Chunk(**json.loads(line)) for line in progress_bar(
                source, total=info["records"], desc="Load cached source pool", unit="record",
                enabled=self.progress)]
        if len(chunks) != info["records"]:
            raise ValueError("Source cache is incomplete; use a new cache directory")
        return chunks, info["input_count"]

    def save_sources(self, chunks, input_count):
        def write(output):
            for chunk in progress_bar(chunks, total=len(chunks), desc="Cache source pool",
                                       unit="record", enabled=self.progress):
                output.write(json.dumps(vars(chunk), ensure_ascii=False) + "\n")
        atomic_write(self.directory / "sources.jsonl", write)
        atomic_write(self.directory / "sources.json", lambda output: json.dump(
            {"records": len(chunks), "input_count": input_count, "signature": self.source_key}, output))

    def load_pool(self, key, chunks):
        import numpy as np
        path = self.directory / ("clusters-" + key[:20])
        if not (path / "complete.json").exists():
            return None
        if json.loads((path / "complete.json").read_text(encoding="utf-8"))["signature"] != key:
            raise ValueError("Cluster cache signature mismatch")
        vectors = np.load(path / "vectors.npy", mmap_mode="r", allow_pickle=False)
        labels = json.loads((path / "labels.json").read_text(encoding="utf-8"))
        if vectors.ndim != 2 or len(vectors) != len(chunks) or len(labels) != len(chunks):
            raise ValueError("Cached vectors/labels do not match the source pool")
        log(f"[query_gen] reusing cached embeddings and clusters for {len(chunks)} sources")
        return ClusteredPool(chunks, labels, vectors)

    def save_pool(self, key, pool):
        import numpy as np
        path = self.directory / ("clusters-" + key[:20])
        atomic_write(path / "vectors.npy", lambda output: np.save(output, pool.emb, allow_pickle=False), "wb")
        atomic_write(path / "labels.json", lambda output: json.dump([int(label) for label in pool.labels], output))
        atomic_write(path / "complete.json", lambda output: json.dump(
            {"records": len(pool.chunks), "signature": key}, output))


class VectorCache:
    """Each successful HTTP embedding batch survives interruption independently."""

    def __init__(self, directory, key):
        path = Path(directory) / ("vectors-" + key + ".sqlite3")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dim INTEGER, value BLOB)")

    @staticmethod
    def key(text):
        return hashlib.sha256((text or " ").encode("utf-8")).hexdigest()

    def cached(self, texts):
        import numpy as np
        if not self.db.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
            return
        positions = {}
        for index, text in enumerate(texts):
            positions.setdefault(self.key(text), []).append(index)
        keys = list(positions)
        for start in range(0, len(keys), 500):
            batch = keys[start:start + 500]
            cursor = self.db.execute("SELECT key, dim, value FROM vectors WHERE key IN (" +
                                     ",".join("?" for _ in batch) + ")", batch)
            for key, dim, value in cursor:
                vector = np.frombuffer(value, dtype="float32")
                if len(vector) != dim:
                    raise ValueError("Incomplete embedding cache vector")
                for index in positions[key]:
                    yield index, vector

    def save(self, texts, vectors):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", [
                (self.key(text), len(vector), vector.tobytes()) for text, vector in zip(texts, vectors)])

    def close(self):
        self.db.close()


class QueryStore:
    def __init__(self, directory, output, key):
        self.db = self.lock = self.output = None
        self.path = Path(output) if output is not None else None
        try:
            if directory is not None:
                directory = Path(directory)
                directory.mkdir(parents=True, exist_ok=True)
                self.lock = sqlite3.connect(directory / "query-writer-lock.sqlite3", timeout=0)
                self.lock.execute("BEGIN EXCLUSIVE")
            database = directory / "queries.sqlite3" if directory is not None else ":memory:"
            self.db = sqlite3.connect(database)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
            self.db.execute("CREATE TABLE IF NOT EXISTS queries (key TEXT PRIMARY KEY, payload TEXT)")
            previous = self.db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
            if previous and previous[0] != key:
                raise ValueError("Query-generation settings/source changed; use a new exp_name")
            if not previous:
                if self.path and self.path.exists() and self.path.stat().st_size:
                    raise ValueError("Existing queries.jsonl has no query checkpoint; use a new exp_name")
                with self.db:
                    self.db.execute("INSERT INTO metadata VALUES ('signature', ?)", (key,))
            cursor = self.db.execute("SELECT value FROM metadata WHERE key='cursor'").fetchone()
            self.cursor = int(cursor[0]) if cursor else 0
            source_count = self.db.execute("SELECT value FROM metadata WHERE key='source_count'").fetchone()
            self.source_count = int(source_count[0]) if source_count else None
            self.count = self.db.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
            if self.path:
                def recover(output):
                    for (payload,) in self.db.execute("SELECT payload FROM queries ORDER BY rowid"):
                        output.write(payload + "\n")
                atomic_write(self.path, recover)
                self.output = self.path.open("a", encoding="utf-8", newline="\n")
        except BaseException:
            self.close()
            raise

    def record(self, job_id, row):
        added, payload = False, None
        with self.db:
            if row:
                key = " ".join(str(row.get("query", "")).lower().split())
                if key:
                    payload = json.dumps(row, ensure_ascii=False, default=str)
                    added = bool(self.db.execute("INSERT OR IGNORE INTO queries VALUES (?, ?)",
                                                  (key, payload)).rowcount)
            self.cursor = max(self.cursor, job_id + 1)
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('cursor', ?)", (str(self.cursor),))
        if added:
            self.count += 1
            if self.output:
                self.output.write(payload + "\n")
                self.output.flush()
                os.fsync(self.output.fileno())
        return added

    def set_source_count(self, count):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('source_count', ?)", (str(count),))
        self.source_count = count

    def rows(self, limit):
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT payload FROM queries ORDER BY rowid LIMIT ?", (limit,))]

    def close(self):
        for resource in (self.output, self.db, self.lock):
            if resource is not None:
                resource.close()
