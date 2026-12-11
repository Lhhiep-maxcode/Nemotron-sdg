import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import pipeline
from retrieval_sdg import execution
from retrieval_sdg.conversation.config import ConversationSimulatorConfig
from retrieval_sdg.conversation.context import ResearchMemory
from retrieval_sdg.conversation.generator import ConversationSimulatorGenerator
from retrieval_sdg.conversation.planner import TurnSpec
from retrieval_sdg.conversation.verifiers import ToolCallVerifier
from retrieval_sdg.query_gen.corpus import Chunk
from retrieval_sdg.query_gen.sampler import GenUnit


TOOLS = [{"function": {"name": "search", "parameters": {"type": "object",
          "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
         {"function": {"name": "memory_read", "parameters": {"type": "object",
          "properties": {"key": {"type": "string"}}, "required": ["key"]}}}]


def _call(name="search", **arguments):
    return {"content": "", "tool_calls": [{"id": "call", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _generator(strict=True, steps=12):
    generator = object.__new__(ConversationSimulatorGenerator)
    generator._config = ConversationSimulatorConfig(
        name="conversation_messages", strict_min_hops=strict, force_first_tool=strict,
        min_turns=1, max_turns=1, min_hops=3, max_steps=steps, allow_clarify=False,
        persona_voice=False, inline_judge=False, gate_query=False)
    generator._verifier = ToolCallVerifier()
    return generator


def test_strict_hops_ignore_early_answers_invalid_calls_and_non_search_tools(monkeypatch):
    generator = _generator()
    calls, requests = [], []
    responses = iter([{"content": "too early"}, _call(), _call("memory_read", key="x"),
                      _call(query="first"), _call(query="second"), _call(query="third"),
                      {"content": "Final answer"}])

    def completion(models, alias, messages, tools, **kwargs):
        requests.append((tools, kwargs["tool_choice"]))
        return next(responses)

    def respond(tool_call, models, user_query, rng):
        calls.append(tool_call["function"]["name"])
        return "{}", False  # simulated search still counts as a tool hop

    monkeypatch.setattr("retrieval_sdg.conversation.generator.call_llm_with_majority_vote", completion)
    env = SimpleNamespace(cfg=generator.config, respond=respond,
                          note_view=lambda *args: None, retrieved_this_hop=False, new_this_hop=0)
    messages = [{"role": "user", "content": "Question"}]
    hops, produced = generator._tool_loop(
        generator.config, {}, env, TOOLS, messages, ResearchMemory(),
        TurnSpec("multi_hop", 3, 12, False), None, "Question", "", "")
    assert hops == 3 and produced
    assert calls == ["search", "search", "search"]
    assert messages[-1]["content"] == "Final answer"
    assert not any(message.get("content") == "too early" for message in messages)
    assert all(choice == "required" and len(tools) == 1 for tools, choice in requests[:-1])
    assert requests[-1][1] == "auto"
    assert sum(message["role"] == "user" for message in messages) == 1


def test_strict_hops_fail_when_server_keeps_ignoring_required_tools(monkeypatch):
    generator = _generator(steps=3)
    monkeypatch.setattr("retrieval_sdg.conversation.generator.call_llm_with_majority_vote",
                        lambda *args, **kwargs: {"content": "Premature answer"})
    env = SimpleNamespace(note_view=lambda *args: None)
    with pytest.raises(RuntimeError, match="Insufficient tool hops: 0/3"):
        generator._tool_loop(generator.config, {}, env, TOOLS,
                             [{"role": "user", "content": "Question"}], ResearchMemory(),
                             TurnSpec("multi_hop", 3, 3, False), None, "Question", "", "")


def test_default_hop_behavior_is_unchanged(monkeypatch):
    generator = _generator(strict=False)
    monkeypatch.setattr("retrieval_sdg.conversation.generator.call_llm_with_majority_vote",
                        lambda *args, **kwargs: {"content": "Immediate answer"})
    hops, produced = generator._tool_loop(
        generator.config, {}, SimpleNamespace(note_view=lambda *args: None), TOOLS,
        [{"role": "user", "content": "Question"}], ResearchMemory(),
        TurnSpec("factual", 3, 3, False), None, "Question", "", "")
    assert produced and hops == 0


def test_full_single_turn_generation_with_simulated_search(monkeypatch):
    generator = _generator()
    monkeypatch.setattr(generator, "get_model", lambda alias: object())
    replies = iter([_call(query="first"), _call(query="second"), _call(query="third"),
                    {"content": "Final multi-hop answer"}])
    monkeypatch.setattr("retrieval_sdg.conversation.generator.call_llm_with_majority_vote",
                        lambda *args, **kwargs: next(replies))
    monkeypatch.setattr("retrieval_sdg.conversation.tools.call_llm",
                        lambda *args, **kwargs: {"content": '{"results":[{"id":"x","text":"Evidence"}]}'})
    result = generator.generate({"query": "Question", "kind": "multi_hop", "tools": json.dumps(TOOLS)})
    messages = json.loads(result["conversation_messages"])
    assert result["hops_taken"] == 3
    assert sum(message["role"] == "user" for message in messages) == 1
    assert sum(message["role"] == "tool" for message in messages) == 3
    assert messages[-1]["content"] == "Final multi-hop answer"


def test_query_generation_rejects_singleton_fallbacks_and_same_document_groups(tmp_path, monkeypatch):
    module = importlib.import_module("retrieval_sdg.query_gen.run")
    a, b = Chunk("a", "A", "doc-a"), Chunk("b", "B", "doc-b")
    source = tmp_path / "input.jsonl"
    source.write_text('{"chunk_id":"a","source_id":"doc-a","text":"A"}\n'
                      '{"chunk_id":"b","source_id":"doc-b","text":"B"}\n', encoding="utf-8")
    observed_k, called_kinds = [], []

    def cluster(*args, **kwargs):
        observed_k.append(kwargs["k"])
        return SimpleNamespace(labels=[0, 0])

    monkeypatch.setattr(module, "build_pool", cluster)
    monkeypatch.setattr(module, "sample_units", lambda *args, **kwargs: [
        GenUnit("factual", [a]), GenUnit("multi_hop", [a]),
        GenUnit("multi_hop", [a, a]), GenUnit("multi_hop", [a, b])])

    def generate(unit, caller):
        called_kinds.append(unit.kind)
        return {"query": "Question across two documents", "kind": unit.kind}

    monkeypatch.setattr(module, "generate_query", generate)
    result = module.run_query_gen({}, source="jsonl", chunks_path=str(source), n_queries=1,
                                  n_clusters=512, validate=False, max_rounds=1,
                                  require_multi_hop=True, cross_doc=True, log=lambda message: None)
    assert observed_k == [1]  # small smoke batches still contain multi-record clusters
    assert called_kinds == ["multi_hop"]
    assert len(result) == 1


def test_fixed_sample_count_rejects_short_preparation_before_clustering(tmp_path, monkeypatch):
    cfg = {"tools": [], "exp_root": str(tmp_path), "exp_name": "run", "progress": False,
           "query_prep": {"dedup": {"threshold": 1.0}}, "engine": {"num_samples": 3}}
    paths = pipeline.exp_paths(cfg, tmp_path)
    paths["output"].mkdir(parents=True)
    paths["queries"].write_text('{"query":"one"}\n{"query":"two"}\n', encoding="utf-8")
    monkeypatch.setattr(pipeline, "cluster_queries", lambda *args, **kwargs: pytest.fail("must fail before clustering"))
    with pytest.raises(SystemExit, match="only 2/3 distinct questions"):
        pipeline.run_query_prep(cfg, tmp_path, None)
    with pytest.raises(ValueError, match="Only 2/3 prepared seeds"):
        execution.run_incremental(cfg, paths["queries"], paths["raw"], paths["artifacts"])
    assert not paths["artifacts"].exists()


def test_fixed_sample_count_never_checkpoints_an_empty_result():
    events = SimpleNamespace(put=lambda *args: pytest.fail("empty result cannot be checkpointed"))
    with pytest.raises(RuntimeError, match="Empty conversation"):
        execution._publish_record({execution.SAMPLE_ID: "seed", "conversation_messages": "[]"},
                                  {"tools": [], "engine": {"num_samples": 100000}}, events)


def test_preparation_selects_requested_count_from_reserve_questions(tmp_path, monkeypatch):
    cfg = {"tools": [], "persona": {"enabled": False}, "exp_root": str(tmp_path),
           "exp_name": "run", "progress": False, "query_prep": {"dedup": {"threshold": 1.0}},
           "engine": {"num_samples": 2}}
    paths = pipeline.exp_paths(cfg, tmp_path)
    paths["output"].mkdir(parents=True)
    paths["queries"].write_text("\n".join(json.dumps({"query": question, "kind": "multi_hop"})
                                          for question in ("First", "Second", "Third", "First")) + "\n",
                                encoding="utf-8")
    monkeypatch.setattr(pipeline, "cluster_queries", lambda rows, **kwargs: [0] * len(rows))
    output = pipeline.run_query_prep(cfg, tmp_path, None)
    seeds = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(seeds) == 2 and all(seed["kind"] == "multi_hop" for seed in seeds)


def test_reusable_sources_have_no_old_source_count_times_rounds_limit(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    source.write_text('{"id":"a","content":"A"}\n{"id":"b","content":"B"}\n', encoding="utf-8")
    cfg = {"models": [], "tools": [], "progress": False, "engine": {"num_samples": 100000},
           "exp_root": str(tmp_path / "experiments"), "exp_name": "reuse",
           "query_gen": {"source": "jsonl", "chunks_path": str(source), "n_queries": 120000,
                         "require_multi_hop": True, "max_rounds": 10,
                         "field_map": {"id_field": "id", "doc_id_field": "id", "text_field": "content"}}}
    def generate(*args, **kwargs):
        assert kwargs["reuse_sources"] is True and kwargs["n_queries"] == 120000
        kwargs["output_path"].parent.mkdir(parents=True)
        kwargs["output_path"].write_text('{"query":"Reusable source question"}\n', encoding="utf-8")
        return [{"query": "Reusable source question"}]
    monkeypatch.setattr("retrieval_sdg.query_gen.run_query_gen", generate)
    assert pipeline.run_query_gen(cfg, tmp_path, None).exists()


def test_legal_config_targets_100k_single_turn_multihop_with_question_reserve(tmp_path):
    from omegaconf import OmegaConf
    config_file = Path(__file__).resolve().parents[1] / "config/legal.yaml"
    cfg = OmegaConf.to_container(OmegaConf.load(config_file), resolve=True)
    engine, query_gen = cfg["engine"], cfg["query_gen"]
    assert engine["num_samples"] == 100000
    assert query_gen["n_queries"] > engine["num_samples"]
    assert engine["min_turns"] == engine["max_turns"] == 1
    assert engine["strict_min_hops"] and engine["min_hops"] >= 3
    assert not engine["allow_clarify"]
    assert not query_gen["coarse"]["enabled"]
    assert query_gen["kind_weights"] == {"multi_hop": 1}
    assert query_gen["require_multi_hop"]
    assert query_gen["embedding"]["concurrency"] == 8
    assert not cfg["query_prep"]["embedding_enabled"]
    assert "embed_model" not in cfg["query_prep"].get("dedup", {})
    seed_path = tmp_path / "seeds.jsonl"
    seed_path.write_text('{"query":"Question","tools":"[]"}\n', encoding="utf-8")
    pipeline.build_config_builder(cfg, seed_path, concurrency=8)
