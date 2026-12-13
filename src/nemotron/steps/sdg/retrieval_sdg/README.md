# retrieval_sdg

Generate multi-turn, retrieval-grounded tool-calling conversations for supervised
fine-tuning (SFT). Each output row contains OpenAI-style `messages`, tool schemas, and
generation metadata.

![Code-derived flow diagram showing query preparation, Data Designer generation, the per-turn research loop, and decoupled evaluation.](assets/retrieval-sdg-flow.png)

## What it does

1. Deduplicates, clusters, and samples seed queries.
2. Plans conversation length, turn type, and research depth.
3. Simulates a user and a tool-using research assistant.
4. Routes retrieval calls to an HTTP service and simulates other tools with an LLM.
5. Compresses model context while retaining the full saved trajectory.
6. Validates, scores, and filters trajectories into SFT-ready JSONL.

The implementation is domain-agnostic. Corpus access, tools, models, endpoints, and
generation behavior are configured in `config/pipeline.yaml`.

Everything for one run lives under `experiments/<exp_name>/output/`, keyed by the
top-level `exp_name`. Reusing a name resumes generation; change it to keep runs side by side.

## Requirements

- Python 3.10+
- Data Designer
- A JSONL query source
- OpenAI-compatible model endpoints
- An HTTP retrieval endpoint for real generation (the included deployment is
  documented in [`retriever/README.md`](retriever/README.md))
- API keys exposed through the environment variables named in the config

Deployment-specific values in `config/pipeline.yaml` read from the environment (with
local-friendly defaults), so no editing is needed to point at your own services — just
export what applies:

| Variable | Sets | Default |
|---|---|---|
| `RETRIEVAL_SDG_CHUNKS_PATH` | corpus JSONL for `query_gen` | `./data/chunks.jsonl` |
| `EMBEDDING_ENDPOINT` / `EMBEDDING_API_KEY` | embedding service + key env-var | `http://localhost:8001/v2/embed` |
| `ASSISTANT_ENDPOINT` / `ASSISTANT_API_KEY` | assistant/judge model server + key env-var | `http://localhost:8000/v1` |
| `USER_MODEL_ENDPOINT` / `USER_MODEL_API_KEY` | user-simulator model server + key env-var | `http://localhost:8000/v1` |
| `RETRIEVAL_ENDPOINT` | retrieval service | empty → retrieval is LLM-simulated (dry run) |

The `*_API_KEY` variables name the env var that holds the key; set both that name and the
key it points to.

To start or rebuild the NeMo Retriever service currently used by the checked-in
configuration, follow [`retriever/README.md`](retriever/README.md). That deployment
serves an already-extracted JSONL corpus; it does not extract PDFs.

## Quick start

Run from this directory:

```bash
pip install -e .

# Optional: synthesize seed queries from the corpus (writes queries.jsonl)
python pipeline.py --config config/pipeline.yaml --stage query_gen

# Prepare seeds: normalize, deduplicate, embed, cluster, sample (writes seeds.jsonl)
python pipeline.py --config config/pipeline.yaml --stage query_prep

# Generate a small smoke-test batch (writes raw.jsonl)
python pipeline.py --config config/pipeline.yaml --stage generate --limit 5

# Validate and filter; --config resolves the judge and the experiment paths
python evaluate.py --config config/pipeline.yaml --judge
```

`--stage all` runs `query_gen` first when a corpus source is configured, then query
preparation and generation. Without a corpus source, it expects `queries.jsonl` in the
experiment output. `--limit N` caps sampled or generated rows. Paths are derived from
`exp_name`; pass `--input`/`--out` to `evaluate.py` to use explicit evaluation files.

### Independent generation, concurrency, and resume

This branch starts from `c676a66f`, before the custom knowledge workflow. The original
query synthesis, global deduplication/clustering, conversation planner, prompts,
personas, retrieval service, tools, and evaluation logic are retained. No additional
reasoning capture or thinking-mode request settings are introduced.

Edit the execution settings in `config/pipeline.yaml`:

```yaml
engine:
  resume: if_possible
  num_process: 2
  concurrency_per_process: 8
  sample_max_attempts: 3
  sample_retry_delay: 1.0
  # Keep the other original engine settings here too.
```

Then run from this directory:

```bash
python pipeline.py --config config/pipeline.yaml --stage all
```

Each process receives a shard of **prepared seed conversations**. It runs up to
`concurrency_per_process` conversations concurrently using the original async Data
Designer entry point. The maximum number of simultaneous conversations is
`num_process * concurrency_per_process`; model-server capacity still bounds throughput.
The settings can also be overridden on the command line:

```bash
python pipeline.py --config config/pipeline.yaml --stage generate --num-process 2 --concurrency-per-process 8
```

Each conversation is checkpointed and appended to `output/raw.jsonl` as soon as it
finishes, even if other conversations in the same DD batch are still running. Rows
arrive in completion order and retain the original `messages`, `tools`, and configured
metadata schema. Internal sample IDs stay in the checkpoint. Without a fixed
`engine.num_samples`, a conversation that the original generator intentionally skips
is recorded as complete without adding a raw row. In a fixed-size run, empty
conversations are retried and remain unfinished unless a non-empty result completes.

Press **Ctrl+C** to cancel. Re-run the same command to resume; completed samples are
skipped and interrupted/failed samples restart from their beginning. On Linux, SIGTERM
also cancels cleanly. Checkpoints under `artifacts/generate/samples.sqlite3` commit each
result before exporting it. Following an abrupt interruption, the next invocation
repairs `raw.jsonl` from those committed results. Keep this checkpoint together with
the output; a legacy raw file without a checkpoint cannot be safely resumed.

`--stage all` reuses existing prepared seeds once a generation checkpoint exists, so
re-running it does not repeat query synthesis or clustering. Query synthesis now has
its own incremental checkpoint and source/vector caches (described below). If stopped
before conversation generation starts, rerunning `all` resumes saved queries and cached
source preparation. `query_prep` rebuilds its seed output when interrupted.

Resume modes (`--resume` overrides `engine.resume`):

- `if_possible`: start a new experiment or resume a compatible checkpoint (default).
- `always`: require an existing compatible checkpoint.
- `never`: require an experiment without a checkpoint; use a new `exp_name` for a fresh run.

You may change process count, concurrency, DD batch size, or sample retry settings while resuming. You may
also increase `--limit` to process more rows from the same prepared seed file; generation
limits select the first N seed rows before DD shuffles the pending rows. Changing the
seed file or generation settings requires a new `exp_name`, preventing mixed results.
Changing `--limit` cannot extend a seed file that preparation previously capped.
Only one generation writer can use an experiment at a time.

`max_parallel_workers` remains a fallback when `concurrency_per_process` is absent.
`buffer_size` only controls DD batching; it no longer controls when raw rows are saved.
Errors leave saved samples intact and return a failure so the next invocation can
retry unfinished samples.

### Sample failures and bounded retries

An empty conversation in a fixed-size run used to raise directly into Data Designer.
Several such failures could trip its non-retryable error-rate gate, abandon most
remaining seeds in that worker, and ultimately produce a missing-Parquet error.
The execution wrapper now handles empty conversations and insufficient tool hops
independently, along with transient OpenAI-compatible API failures.

`engine.sample_max_attempts` defaults to **3 total attempts per sample per invocation**,
including the first attempt. `engine.sample_retry_delay` defaults to 1 second,
multiplied by the failed attempt number (1 second, then 2 seconds). Each attempt
starts with a fresh copy of the same seed/persona/tools and uses the same original
conversation algorithm and quality requirements. The CLI can override the attempt cap:

```bash
python -u pipeline.py --config config/legal.yaml --stage generate --limit 60000 --sample-max-attempts 3 --resume if_possible --progress
```

After exhausting these attempts, the sample stays **unfinished** in the generation
checkpoint; it is neither saved to raw nor counted as completed. The worker continues
with other seeds. Data Designer may write an internal empty bookkeeping row in its
own artifacts, but the SFT `raw.jsonl` output only receives accepted non-empty results.
The parent tqdm bar advances only after those accepted results are committed.
If samples remain unfinished at the end, the command still exits with an error and
an accurate pending count; rerunning generation retries those seeds and skips saved
ones. Retries are bounded, rather than continuing indefinitely.

Every failed attempt is appended to `artifacts/generate/failures.jsonl`, with the
sample ID, error type/message, attempt number, whether another attempt follows,
and worker log path. The console prints the first ten failures, every hundredth
failure thereafter, and every fatal failure; the file retains all entries across
resumes. It is diagnostic history, not a list of currently unfinished samples.
The SQLite checkpoint remains authoritative for completion.

Authentication, invalid-request/model configuration, and programming errors continue
to surface as fatal errors with their cause. The global Data Designer error gate is
not disabled. Worker OpenTelemetry metrics listeners are disabled where supported,
preventing the processes from all trying to bind the default metrics port.

For responses with no content or tool calls, the worker log also reports model alias,
`finish_reason`, completion-token count, and `max_tokens`, without recording the
prompt or reasoning text. For example, `finish_reason=length` indicates a model output
limit was reached and helps explain repeated empty answers. These retries do not
guarantee success if the endpoint consistently returns unusable output.

Existing checkpoints remain compatible. Stop the current run, update the code, and
run `--stage generate --resume if_possible` with the original config/experiment/seeds.
The retry keys are execution settings and may be added to that config; no
`query_prep` rerun or new experiment is needed to apply this handling.

### Map raw samples to their original questions

`raw.jsonl` is in completion order; its line numbers do not correspond to those in
`queries.jsonl` or `seeds.jsonl`. The generation checkpoint already stores an exact
seed ID for every completed raw result. Export these links, including for existing
runs, with:

```bash
python -u map_samples.py --config config/legal.yaml --progress
```

Run after generation finishes, or stop generation with Ctrl+C first. The command
uses the experiment's writer lock to avoid racing with appends or resume recovery.
It writes `output/sample_map.jsonl` with one entry per raw row:

```json
{"raw_line": 1, "sample_id": "<deterministic seed hash>", "seed_line": 37, "query_lines": [108], "query": "Original seed question"}
```

All line numbers are **one-based physical file lines**. `sample_id` is the internal
resume ID; `seed_line` identifies its row in `seeds.jsonl`, and `query_lines` lists
matching rows in `queries.jsonl`. Duplicate question texts list all matching query
lines because the original seed format did not retain a unique query-row ID.
The link to the seed remains exact even when personas rephrase the opening user turn.

Keep the original `seeds.jsonl`, `queries.jsonl`, and
`artifacts/generate/samples.sqlite3` with the raw output. The mapper verifies the seed
file hash and every raw payload/order against the checkpoint before publishing its
output. It refuses missing/inconsistent inputs instead of guessing an association.
An interrupted raw export must first be repaired by resuming generation.

The command reads these inputs and creates a separate mapping file; it does not
change the raw schema or generation checkpoint. Use `--output /path/to/map.jsonl`
to choose another destination and rerun the command after more conversations finish
to refresh the mapping.

### Progress and logs

Progress is enabled by default (`progress: true` at the top level). Run with:

```bash
python -u pipeline.py --config config/pipeline.yaml --stage all --progress
```

The input and generation bars deliberately have separate totals:

| Bar | Total / meaning |
|---|---|
| Read source JSONL once | Counts usable source records during the single input pass; total becomes known after the scan |
| Load cached source pool | Number of source records restored from the saved pool on restart |
| Embed source | Pool records; completed cached vectors count immediately, only missing vectors need requests |
| Build reusable question groups | Question groups prepared lazily as request slots become available |
| Question attempts | Candidate requests completed in the current top-up pass |
| Saved synthetic queries | Target question count; starts at checkpointed queries and advances after durable saving |
| Load/prepare questions | Input question JSONL records; question embedding can be disabled |
| Format/save seed JSONL | Number of selected seeds being formatted/written |
| Conversations completed | Number of prepared seed JSONL records selected for generation (capped by `--limit`) |

The conversation bar starts at the number already checkpointed on resume and advances
only after a new sample is committed and its raw row flushed. Intentional skips count
as completed work without a raw row, matching the original filtering. Completed samples
are not counted twice. ETA reflects completed samples; it is unavailable before the
first completion and may be inaccurate when conversation lengths vary.

Stage messages go immediately to stderr, including when output is redirected. Long
preparation operations show an elapsed-time tqdm status and emit a heartbeat every
30 seconds while progress is enabled.
Startup also reports configuration loading, importing Data Designer, provider
validation, and output-directory creation. If an import or filesystem operation is
slow, the active step remains visible with elapsed time and 30-second heartbeats.
Query checkpoint recovery, restoring cached vectors/clusters, and waiting for
query-generation requests also have heartbeats, including before the first result.
These messages indicate that the step is still active; record counters advance
only when their corresponding work completes. Console logs are not automatically
saved to a file; use the redirection command below to retain them.
Query-generation exceptions report their type/status instead of being silently dropped;
the prompts and document text are not logged. The validation message now reflects the
actual `validate` setting. Opaque clustering operations report elapsed time rather
than an invented item percentage.

The parent owns the conversation bar. Each Data Designer worker writes detailed logs
to `artifacts/generate/attempt-*/worker-*/worker.log`; the console prints each log path
and worker status. A worker-owned logging FileHandler keeps HTTP request logs,
warnings, and errors on a separate file stream that stays open through background
thread shutdown. Data Designer automatic stream-handler configuration is disabled
where supported (older versions are rebound before generation), and its worker TUI
is disabled in favour of the parent tqdm bar. This prevents late requests from
logging to a closed redirected stderr stream; real request/generation errors remain
visible in the worker log and failure status.

To apply this logging fix to an existing run, stop it with Ctrl+C, update the code,
and rerun the same `--stage generate ... --resume if_possible` command. Retain the
same config, seeds, output, and checkpoint; no query preparation is needed.

To capture console output as well on Linux:

```bash
python -u pipeline.py --config config/pipeline.yaml --stage all --progress > pipeline.log 2>&1
tail -f pipeline.log
```

Use `--no-progress` to suppress bars. This does not change sample selection, model
requests, output schema, or checkpoint compatibility.

### Legal data: 100,000 single-turn, multi-hop samples

`config/legal.yaml` targets 100,000 saved conversations with one user question and
at least three valid `search` rounds before the final answer. The supplied corpus
mapping (`content`, `lawId`), paths, model names, tools, and conversation concurrency remain.
The new experiment name is `legal_sdg_1turn_multihop_100k` so old seeds/checkpoints
are not reused for this changed generation behavior.

```bash
python -u pipeline.py --config config/legal.yaml --stage all --progress
```

The count and hop settings are explicit:

```yaml
query_gen:
  n_queries: 120000
  pool_size: all
  reuse_sources: true
  neighbor_pool_size: 16
  coarse: {enabled: false}
  max_rounds: 10
  kind_weights: {multi_hop: 1}
  require_multi_hop: true
  multi_hop_chunks: 3
  cross_doc: true
  clustering: {algo: kmeans, k: 512}
  embedding:
    backend: cohere
    # keep the configured endpoint and api_key_env
    concurrency: 8
    batch_size: 64
    timeout: 120
    retries: 3
query_prep:
  embedding_enabled: false
  sample: {n_target: 100000}
engine:
  num_samples: 100000
  min_turns: 1
  max_turns: 1
  min_hops: 3
  max_steps: 12
  force_first_tool: true
  strict_min_hops: true
  allow_clarify: false
```

Question synthesis targets 120,000 questions to provide a reserve before selecting
100,000 seeds. The entire source corpus is loaded, embedded, and clustered once,
then cached. Coarse sampling is off; `pool_size: all` also bypasses coarse downsampling
to retain every source. Strict multi-hop question generation
rejects factual/singleton fallbacks and requires at least two mapped document IDs.
The cluster count is capped for small smoke batches so groups can still contain
multiple documents. Sources can be reused across question jobs, so the question count
is no longer capped at one question per source group. Top-up is bounded to ten
query-only passes and does not reload/embed/cluster the pool. `query_prep.embedding_enabled:
false` assumes generated questions are unique and skips query deduplication,
embedding, and re-clustering entirely. No question `embed_model` is needed in this
mode; source cluster IDs are retained (missing IDs use one default group). Blank
questions are still skipped. Cheap exact duplicate checks during query synthesis
remain, as before. Other configs default to `embedding_enabled: true` and keep the
original query embedding/dedup/clustering path.

`engine.num_samples` caps selected seeds and requires that many usable prepared
questions before expensive conversation generation. A successful full run in this
fresh experiment saves 100,000 non-empty raw conversations. If question generation
or preparation is insufficient, the run reports the shortfall instead of claiming
the target is complete. The 20,000 reserve does not guarantee that an arbitrarily
small corpus or failing endpoint can supply the target. Increase input data,
`query_gen.n_queries`, or `max_rounds` when preparation reports a shortfall.

`strict_min_hops` is opt-in. Until the minimum is met, the assistant receives only
configured retrieval-tool schemas (`search` here) and required tool choice. Invalid
arguments and unrelated memory calls do not count. If a server ignores required
tool choice and answers early, the code retries within `max_steps`; exhausting the
budget leaves the sample unfinished. Empty final conversations also remain
unfinished in fixed-size runs. Re-run the same command to retry those samples while
retaining completed rows. No extra LLM judge is used. Other configs keep the original
hop behavior unless they enable this flag.

One user turn may include several assistant tool-call messages, tool results, and a
final assistant answer. With an empty resolved `retrieval.endpoint`, `search` responses
are simulated by `aux_response_model`; three hops then mean three simulated search
rounds, not verified retrieval from three distinct documents. `RETRIEVAL_ENDPOINT`
in the environment can enable the HTTP retrieval backend instead.

The supplied 64 processes x 8 concurrency allow 512 concurrent conversations;
`query_gen.max_workers: 256` applies to question synthesis. Tqdm shows the 100,000
selected conversation records and restores completed counts on resume. `--limit N`
temporarily caps the count for a smoke test; use a different `exp_name` for a full
run if that smoke test prepared fewer seeds. Keep the same experiment name for
ordinary cancel/resume.

### Concurrent context embedding

`query_gen.embedding.concurrency` controls simultaneous HTTP embedding requests for
both Cohere-compatible and NIM endpoints. `batch_size` is the number of context
records in each request. The legal config uses eight requests and 64 records per
request, so at most eight batches / 512 context records are in flight. These settings
are independent of `query_gen.max_workers` (question LLM calls) and
`engine.num_process * concurrency_per_process` (conversation generation).

Embedding requests use one async HTTP client with bounded workers and a connection
pool. The tqdm bar counts successfully embedded records as requests finish. Vectors
are written back to their original input offsets, preserving document/vector alignment
when batches finish out of order. The implementation keeps one output matrix and
only a bounded number of batches in flight; it does not queue the whole corpus as
HTTP tasks. A malformed or failed batch stops the stage and cancels outstanding
requests rather than returning a partially filled matrix. `timeout` applies to HTTP
operations; `retries` is the maximum number of attempts per batch, including the first.
Retries do not increment progress twice.

Adjust `concurrency` and `batch_size` in `config/legal.yaml` to match your embedding
server's throughput. Increasing concurrency does not guarantee a linear speedup. The
source/context embedding and clustering remain because they construct the multi-hop
document groups; with coarse disabled and question embedding disabled, the legal
config does not load a local MiniLM model. Local `backend: minilm` remains available
for other configs and does not use HTTP concurrency.

Run the same command with `--progress`. Loading, counting, source embedding, question
generation, no-model question preparation, seed formatting/writing, and conversation
generation all have tqdm output. Library operations without record-level progress
(clustering, group selection, persona loading) show elapsed time instead of a fake
percentage. Existing generation checkpoints still resume without rerunning preparation;
use a new experiment name only when you want to regenerate seeds using the new
preparation settings.

### Query generation flow

The flow is now:

```text
read sources once -> embed once -> cluster once -> cache pool
                                                    |
                      build reusable multi-hop groups
                                                    |
                    async question requests -> checkpoint -> queries.jsonl
                                                    |
                    top up failed/duplicate questions using the same pool
```

`pool_size: all` uses the entire usable JSONL corpus. An integer such as `8192` instead
keeps one fixed reservoir sample, which is also embedded just once. It trades source
coverage for lower initial embedding/memory/storage costs; it does not cap the number
of questions when `reuse_sources: true` is enabled. `neighbor_pool_size` controls how
many close neighbours can be varied when an anchor is reused. Source clusters are
visited round-robin, and each cluster's anchors cycle through shuffled source records.
Multi-hop jobs select related neighbours, preferring different mapped document IDs.
The same source may appear in many questions, but a group does not repeat a source
record within itself. Saved question text is deduplicated across passes and restarts.

`query_gen.max_workers` bounds native async LLM requests. The implementation creates
only that many workers and builds question groups lazily; it does not submit 120,000
requests at once. The first pass attempts the target count, and later passes only fill
failed/rejected/duplicate questions. They reuse the same embeddings and cluster labels.

### Query cache, incremental saving, and resume

Each successful unique question is committed to SQLite and appended/flushed to
`output/queries.jsonl` immediately in completion order. The file appears before
question generation finishes. `seeds.jsonl` still appears after `query_prep` completes,
and `raw.jsonl` is still saved per completed conversation. Normal `--stage all` waits
for query generation to finish before reading the question file for preparation.

Artifacts live under the experiment's `artifacts/query_gen/`:

| Artifact | Purpose |
|---|---|
| `queries.sqlite3` | Durable question records, duplicate keys, and resume cursor |
| `source_cache/pool-*/sources.jsonl` | Selected source text and provenance; avoids re-reading the original corpus |
| `source_cache/pool-*/clusters-*/vectors.npy` | Completed source embedding matrix, loaded via memory mapping on restart |
| `source_cache/pool-*/clusters-*/labels.json` | Completed cluster labels |
| `embedding_cache/vectors-*.sqlite3` | Per-text HTTP embedding cache; successful batches survive interruption before the full pool is ready |

Re-run the same command and experiment name to resume. Completed questions are skipped;
missing questions use fresh jobs from the cached pool. If embedding was interrupted,
only missing context vectors are requested again. If all questions are already saved,
query generation skips source preparation entirely. Partial output-file writes are
repaired from SQLite on restart without duplicating committed questions. A failure
does not return a partially filled embedding matrix.

Cache signatures include source path/size/modification time, field mapping, pool
selection, embedding model/endpoint/input type, and clustering configuration. Question
checkpoints also check question-model parameters, prompts, and grouping/validation
settings. Incompatible settings fail explicitly instead of mixing data. You may change
request concurrency, batch size, timeout, query target, and top-up budget while resuming.
If the embedding weights change behind the same endpoint/model name, set
`query_gen.embedding.cache_revision` to a new value and use a new experiment.

Keep the artifacts with the experiment output. Only one query-generation writer may
use an experiment at a time. Query resume is automatic; the existing `--resume` flag
continues to control conversation-generation checkpoints. For fresh query generation,
use a new `exp_name`. Files produced by the older code have no query checkpoint:
they cannot be adopted safely automatically. Use a new experiment for the cached
workflow, or use `--stage query_prep` / `--stage generate` to consume a complete existing
`queries.jsonl` without regenerating it. Embeddings/questions that the old running
process kept only in RAM cannot be recovered by the new cache.

The first cached run must perform the one-time embedding/clustering work. With
`pool_size: all`, its matrix and source-text snapshot are larger than the former
8192-record pool. Subsequent query top-ups and compatible restarts reuse that work.
JSONL source caching is automatic; LanceDB still loads its precomputed vectors once
per run. LanceDB users should version their source settings when the table changes.

`query_gen.n_queries` sets the target number of synthesized seed questions before
query deduplication and conversation generation. With `source: jsonl`, set it to
`auto` (or `null`) to derive the target from the number of usable input records:

```yaml
query_gen:
  source: jsonl
  chunks_path: /path/to/input.jsonl
  n_queries: auto
  field_map:
    text_field: content
    id_field: id
    doc_id_field: id
```

The input count is collected during the single source-reading pass using the configured
field mapping: blank/invalid JSON lines, non-object rows, empty text, and rows without
a mapped chunk/document ID are skipped. Auto uses the full usable corpus count even
when `pool_size` selects a bounded subset; it no longer requires a separate source
scan. `--limit N` overrides the question target, but does not shrink an explicitly
configured source pool. Explicit integer targets keep their original behavior; omitting `n_queries`
still defaults to 400. Auto counting applies to JSONL sources only.

For example, 10,000 usable input rows means a target of 10,000 seed questions. The
original sampling and clustering still apply: this does not guarantee one question
per input row. Failed candidates, exhausted generation rounds, deduplication, and
skipped conversations can reduce the final number of raw samples. On resume, an
existing generation checkpoint reuses prepared seeds and does not recount the corpus.
Use a new `exp_name` to regenerate queries with a changed target or input.

![Query generation flow from JSONL or LanceDB through topical generation units, optional retrieval validation, bounded top-up rounds, and query preparation.](assets/query-generation-flow.png)

## Configure

Update `config/pipeline.yaml` before generation:

| Section | Key settings |
|---|---|
| Top level | `exp_name`, `exp_root` (all outputs go to `experiments/<exp_name>/output/`) |
| `query_gen` | optional corpus-grounded seed synthesis: source, chunks/lancedb, `n_queries`, embedding |
| `query_prep` | `embedding_enabled`, optional dedup/embedding/clustering, target sample size |
| `persona` | enable; `hf_dataset` (HF repo id/URL) or `local_path` to load personas into seeds; else DD Person sampler (`locale`) |
| `providers` | provider name, endpoint, `api_key_env` (the env-var **name**, not the key) |
| `models` | four required aliases and inference parameters |
| `retrieval` | endpoint, tool names, `top_k`, oversampling, timeout, headers, field map |
| `tools` | OpenAI-format function schemas |
| `engine` | turns, hops, steps, context compression, judging, persona behavior |

The required model aliases are:

| Alias | Responsibility |
|---|---|
| `assistant_model` | Research, tool calls, and final answers |
| `user_model` | Openings, follow-ups, and clarification replies |
| `aux_response_model` | Responses for tools without real backends |
| `judge_model` | Optional query and trajectory checks |

Tool names listed in `retrieval.tools` are routed to the HTTP client. Every other tool
is simulated by `aux_response_model`. The default config provides `search`,
`memory_read`, and `memory_write`.

### Persona sources

`persona` supports two mutually exclusive sources:

1. **Hugging Face / local file** — set `persona.hf_dataset` to a repo id
   (`nvidia/Nemotron-Personas-Vietnam`) or a full dataset URL
   (`https://huggingface.co/datasets/nvidia/Nemotron-Personas-Vietnam`).
   Optionally set `persona.local_path` to a downloaded parquet/jsonl to skip the
   download. Personas are sampled and written into `seeds.jsonl` during
   `query_prep`; the Data Designer Person sampler is skipped at `generate`.
2. **DD Person sampler** — leave `hf_dataset` / `local_path` unset and use
   `locale` (requires `data-designer download personas --locale <locale>`).

### Retrieval API mapping

`retrieval.field_map` adapts service-specific request and response schemas. The client:

- requests `top_k * oversample_factor` results;
- deterministically samples back to `top_k` per seed row;
- preserves result order after sampling;
- assigns a stable content-hash id when a chunk has no id.

`top_k` is controlled by config, not by model-generated arguments.

## Runtime flow

For each seed, `ConversationSimulatorGenerator` creates one shared message list. On each
user turn it:

1. builds a bounded assistant view and attaches tool schemas;
2. requests one or more research steps, forcing tool use until `min_hops` when enabled;
3. sanitizes and schema-validates each tool call;
4. executes retrieval calls or simulates non-retrieval tools;
5. appends tool results and updates the research scratchpad;
6. stops on a tool-free answer, repeated retrieval stalls, or `max_steps`;
7. generates the next user follow-up and repeats.

The saved trajectory retains full tool results and `reasoning_content`. Later model
calls receive a compacted view: the system prompt and current turn remain visible,
older tool results may become references or snippets, and prior reasoning is not
replayed.

Tool-calling uses direct OpenAI-compatible clients because some Data Designer facades
do not preserve tool-call names correctly.

## Evaluation

Evaluation is separate from generation, so raw trajectories can be re-scored without
regenerating them.

The deterministic gate requires:

- at least one tool call;
- no schema-invalid recorded tool calls;
- at least one retrieval-shaped result;
- a final tool-free assistant answer;
- no cited chunk id that was never retrieved (citation integrity — the hard grounding
  guarantee).

Because the objective gate requires a real retrieval call, degenerate zero-hop rows
cannot reach the SFT set — so generation leaves `force_first_tool: false` (an A/B run
showed the query, not the flag, drives first-turn tool use) and lets the gate enforce
the guarantee.

Evaluation also reports answer/evidence character n-gram overlap as a diagnostic. It is
a weak exact-substring proxy (paraphrased answers score low; the observed median is
~0.11), so it is **report-only by default**. If you gate on it, set `--min-overlap` low
(~0.02–0.03, to catch only true zero-grounding) and calibrate per corpus — a larger
value discards well-grounded rows.

With `--judge`, an LLM adds a defect gate plus a 1-5 quality score. Any configured
disqualifier rejects the row; clean rows must also meet `--min-quality`.

The SFT rows keep assistant `reasoning_content` by default: the chain-of-thought is a
training target — the whole point of the SDG — and the assistant model is a config knob,
so the trace is the transferable asset. Pass `--strip-reasoning` if your training recipe
trains only on the final answer and tool calls.

## Outputs

All under `experiments/<exp_name>/output/`:

| File | Contents |
|---|---|
| `queries.jsonl` | Synthesized seed queries (only when `query_gen` runs) |
| `seeds.jsonl` | Deduplicated, clustered, sampled seeds fed to generation |
| `raw.jsonl` | Generated trajectories before decoupled evaluation (keeps `reasoning_content`) |
| `sft.jsonl` | Trajectories that passed enabled gates (keeps `reasoning_content` by default) |
| `summary.json` | Keep rate and aggregate cluster, hop, grounding, and score metrics |

Per-row eval detail (objective + rubric) is not written to disk; it lives only in the
checkpointed DataDesigner artifacts and is aggregated into `summary.json`.

Raw rows contain:

```json
{
  "messages": [],
  "tools": [],
  "cluster_id": "c003",
  "hops_taken": 4,
  "conversation_status": true,
  "trajectory_judgment": "{}",
  "retrieval_log": "[]"
}
```

Some metadata values are serialized JSON strings because they pass through Data
Designer side-effect columns. Parse them before analysis.

## Code map

```text
retrieval_sdg/
├── config/pipeline.yaml       runtime configuration
├── pipeline.py                query preparation and generation driver
├── evaluate.py                deterministic and LLM evaluation
├── retriever/                 NeMo Retriever server, ingestion, and systemd units
├── retrieval_sdg/
│   ├── plugin.py              Data Designer registration
│   ├── query_prep/            embedding, deduplication, clustering, sampling
│   ├── conversation/          planning, generation, tools, context, judges, prompts
│   ├── retrieval/client.py    retrieval HTTP adapter
│   └── core/                  model clients, persona formatting/loader, message helpers
└── tests/                     focused unit tests
```

## Tests

```bash
pytest -q tests
```

The focused suite covers deduplication, retrieval-client behavior, and tool-call schema
verification. Full generation requires reachable model and retrieval endpoints; run a
small `--limit` batch and evaluate it before starting a large job.
