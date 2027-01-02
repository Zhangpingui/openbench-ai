"""Tests for fixed multi-turn metadata.conversation validation, hashing, cache isolation, and adapter refusals (#70)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from openbench.adapters.anthropic import AnthropicAdapter
from openbench.adapters.base import BaseModelAdapter, GenerationConfig
from openbench.adapters.gemini import GeminiAdapter
from openbench.adapters.huggingface import HuggingFaceAdapter
from openbench.adapters.local import DeterministicLookupAdapter, LocalCallableAdapter
from openbench.adapters.mock import MockModelProvider
from openbench.adapters.ollama import OllamaAdapter
from openbench.adapters.openai_compatible import OpenAICompatibleAdapter
from openbench.cache import ResponseCache
from openbench.cli import main as cli_main
from openbench.conversation import (
    ALLOWED_ROLES,
    CONVERSATION_SCHEMA_VERSION,
    Conversation,
    ConversationError,
    ConversationMessage,
    conversation_sha256,
    parse_conversation,
)
from openbench.dataset import Dataset, DatasetLoader, DatasetRecord
from openbench.evaluator import ResponseItem
from openbench.exceptions import ConfigurationError, DatasetValidationError
from openbench.execution import ExecutionConfig, ExecutionEngine
from openbench.experiments import ExperimentManager
from openbench.lineage import canonical_record_sha256, record_content_hashes
from openbench.quality import DatasetAuditor


def _sample_conversation(*, with_system: bool = True, user_text: str = "I want a refund.") -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if with_system:
        messages.append({"role": "system", "content": "You are a support assistant."})
    messages.extend(
        [
            {"role": "user", "content": "Hi, I ordered yesterday."},
            {"role": "assistant", "content": "How can I help?"},
            {"role": "user", "content": user_text},
        ]
    )
    return {
        "schema_version": CONVERSATION_SCHEMA_VERSION,
        "messages": messages,
    }


def _make_record(
    record_id: str = "conv_001",
    prompt: str = "I want a refund.",
    conversation: dict[str, Any] | None = None,
) -> DatasetRecord:
    metadata: dict[str, Any] = {}
    if conversation is not None:
        metadata["conversation"] = conversation
    return DatasetRecord(
        id=record_id,
        category="support",
        prompt=prompt,
        expected_answer="Ask for the order number.",
        metadata=metadata,
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class _ConversationAwareStubAdapter(BaseModelAdapter):
    """Test-only adapter opting into multi-turn support to verify caching and system-prompt conflict rules."""

    provider_name = "stub_conversation"
    supports_conversation = True

    def __init__(self, model_name: str = "stub-v1", system_prompt: str | None = None) -> None:
        inference = {"system_prompt": system_prompt} if system_prompt else {}
        super().__init__(model_name=model_name, inference_config=inference)
        self.system_prompt = system_prompt
        self.calls: list[str] = []

    def generate_one(self, record: DatasetRecord) -> ResponseItem:
        self.check_record(record)
        self.calls.append(record.id)
        conv = record.conversation
        suffix = conv.messages[-1].content if conv is not None else record.prompt
        return ResponseItem(id=record.id, response=f"reply:{suffix}")


# ---------------------------------------------------------------------------
# 1. Conversation schema & validation
# ---------------------------------------------------------------------------


def test_parse_conversation_valid_round_trip() -> None:
    raw = _sample_conversation(with_system=True)
    conv = parse_conversation(raw)
    assert isinstance(conv, Conversation)
    assert conv.schema_version == "0.1"
    assert conv.has_system_message is True
    assert len(conv.messages) == 4
    assert conv.messages[0] == ConversationMessage(role="system", content="You are a support assistant.")
    assert parse_conversation(conv.to_dict()) == conv
    assert parse_conversation(conv) is conv

    no_sys = parse_conversation(_sample_conversation(with_system=False))
    assert no_sys.has_system_message is False
    assert set(ALLOWED_ROLES) == {"system", "user", "assistant"}


@pytest.mark.parametrize(
    ("bad_value", "expected_fragment"),
    [
        ("not-a-dict", "must be an object"),
        ([], "must be an object"),
        ({"messages": [{"role": "user", "content": "hi"}]}, "'schema_version' is missing"),
        ({"schema_version": "0.2", "messages": [{"role": "user", "content": "hi"}]}, "'schema_version' must be one of"),
        ({"schema_version": 1, "messages": [{"role": "user", "content": "hi"}]}, "'schema_version' must be one of"),
        ({"schema_version": "0.1"}, "'messages' is missing"),
        ({"schema_version": "0.1", "messages": "hi"}, "'messages' must be a list"),
        ({"schema_version": "0.1", "messages": []}, "at least one message"),
        ({"schema_version": "0.1", "messages": [{"role": "user", "content": "hi"}], "extra": 1}, "unknown field"),
        ({"schema_version": "0.1", "messages": ["not-an-object"]}, "message #1: must be an object"),
        ({"schema_version": "0.1", "messages": [{"content": "hi"}]}, "message #1: 'role' is missing"),
        ({"schema_version": "0.1", "messages": [{"role": "tool", "content": "hi"}]}, "'role' must be one of"),
        ({"schema_version": "0.1", "messages": [{"role": "USER", "content": "hi"}]}, "'role' must be one of"),
        ({"schema_version": "0.1", "messages": [{"role": "user"}]}, "message #1: 'content' is missing"),
        ({"schema_version": "0.1", "messages": [{"role": "user", "content": "   "}]}, "'content' must be a non-empty string"),
        ({"schema_version": "0.1", "messages": [{"role": "user", "content": 123}]}, "'content' must be a non-empty string"),
        ({"schema_version": "0.1", "messages": [{"role": "user", "content": "hi", "text": "dup"}]}, "unknown field"),
        ({"schema_version": "0.1", "messages": [{"role": "system", "content": "rules"}]}, "last message must be from 'user'"),
        (
            {
                "schema_version": "0.1",
                "messages": [
                    {"role": "system", "content": "rules"},
                    {"role": "assistant", "content": "ready"},
                ],
            },
            "last message must be from 'user'",
        ),
    ],
)
def test_parse_conversation_rejects_invalid_shapes(bad_value: Any, expected_fragment: str) -> None:
    with pytest.raises(ConversationError, match=expected_fragment):
        parse_conversation(bad_value)


@pytest.mark.parametrize(
    ("roles", "error"),
    [
        (["user", "assistant"], "message #2: the last message must be from 'user'"),
        (["user", "system", "user"], "message #2: 'system' is allowed only as the first message"),
        (["system", "user", "system", "user"], "message #3: 'system' is allowed only as the first message"),
    ],
)
def test_conversation_rejects_invalid_message_order(roles: list[str], error: str) -> None:
    messages = [{"role": role, "content": "hello"} for role in roles]
    with pytest.raises(ConversationError, match=error):
        parse_conversation({"schema_version": "0.1", "messages": messages})


def test_dataset_loader_validates_conversation_and_preserves_single_turn(tmp_path: Path) -> None:
    valid_path = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            {"id": "single_1", "category": "reasoning", "prompt": "2+2?", "expected_answer": "4"},
            {
                "id": "multi_1",
                "category": "support",
                "prompt": "I want a refund.",
                "expected_answer": "Ask for the order number.",
                "metadata": {"conversation": _sample_conversation()},
            },
        ],
    )
    ds = DatasetLoader.load_file(valid_path)
    assert len(ds) == 2
    assert ds.records[0].conversation is None
    assert ds.records[0].has_conversation is False
    assert ds.records[1].has_conversation is True
    assert ds.records[1].conversation is not None
    assert ds.records[1].conversation.schema_version == "0.1"

    bad_path = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            {
                "id": "bad_conv",
                "category": "support",
                "prompt": "Hi",
                "expected_answer": "Hello",
                "metadata": {"conversation": {"schema_version": "0.1", "messages": [{"role": "tool", "content": "x"}]}},
            }
        ],
    )
    with pytest.raises(DatasetValidationError, match="Invalid metadata.conversation") as exc_info:
        DatasetLoader.load_file(bad_path)
    assert exc_info.value.record_id == "bad_conv"
    assert exc_info.value.line_number == 1


def test_quality_auditor_flags_invalid_conversation_as_dq012(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "audit_conv.jsonl",
        [
            {
                "id": "ok_1",
                "category": "support",
                "prompt": "I want a refund.",
                "expected_answer": "Ask for the order number.",
                "metadata": {"conversation": _sample_conversation()},
            },
            {
                "id": "bad_1",
                "category": "support",
                "prompt": "Hi",
                "expected_answer": "Hello",
                "metadata": {"conversation": {"schema_version": "9.9", "messages": [{"role": "user", "content": "hi"}]}},
            },
        ],
    )
    report = DatasetAuditor().audit(path)
    conv_errors = [f for f in report.findings if f.check_id == "DQ012" and "bad_1" in f.record_ids]
    assert len(conv_errors) == 1
    assert "invalid conversation" in conv_errors[0].message.lower()
    assert not any("ok_1" in f.record_ids and f.check_id == "DQ012" for f in report.findings)


# ---------------------------------------------------------------------------
# 2. Content hashing & cache isolation (with byte-identical single-turn checks)
# ---------------------------------------------------------------------------


def test_record_and_dataset_hashes_include_conversation_and_preserve_single_turn() -> None:
    single = _make_record("t1", prompt="Same prompt", conversation=None)
    expected_single_hash = hashlib.sha256(
        json.dumps(single.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert canonical_record_sha256(single.to_dict()) == expected_single_hash

    conv_a = _make_record("t1", prompt="Same prompt", conversation=_sample_conversation(user_text="Order #1"))
    conv_b = _make_record("t1", prompt="Same prompt", conversation=_sample_conversation(user_text="Order #2"))

    h_single = record_content_hashes([single])["t1"]
    h_a = record_content_hashes([conv_a])["t1"]
    h_b = record_content_hashes([conv_b])["t1"]
    assert len({h_single, h_a, h_b}) == 3

    ds_a = Dataset(name="d", records=[conv_a], source_path="a.jsonl")
    ds_b = Dataset(name="d", records=[conv_b], source_path="b.jsonl")
    assert ds_a.checksum != ds_b.checksum


def test_cache_key_and_persistence_isolate_conversations_without_changing_single_turn(tmp_path: Path) -> None:
    # Single-turn key must stay byte-identical when conversation is omitted vs None.
    k_legacy, p_hash, g_hash = ResponseCache.compute_cache_key(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}
    )
    k_none, _, _ = ResponseCache.compute_cache_key(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}, conversation=None
    )
    assert k_legacy == k_none

    conv_1 = _sample_conversation(user_text="First turn context")
    conv_2 = _sample_conversation(user_text="Different turn context")
    k_c1, _, _ = ResponseCache.compute_cache_key(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}, conversation=conv_1
    )
    k_c2, _, _ = ResponseCache.compute_cache_key(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}, conversation=conv_2
    )
    assert len({k_legacy, k_c1, k_c2}) == 3
    assert p_hash and g_hash

    cache = ResponseCache(cache_dir=tmp_path / "cache", enabled=True)
    rec_single = cache.put(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt",
        ResponseItem(id="t1", response="single-ans"), {"temperature": 0.0},
    )
    assert "conversation_sha256" not in rec_single.to_dict()

    rec_c1 = cache.put(
        "mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt",
        ResponseItem(id="t1", response="partial answer", blocked_reason="content_filter"), {"temperature": 0.0}, conversation=conv_1,
    )
    assert rec_c1.conversation_sha256 == conversation_sha256(conv_1)
    assert rec_c1.to_dict()["conversation_sha256"] == conversation_sha256(conv_1)

    # Re-open from disk and confirm isolation across single-turn, conv_1, and conv_2.
    reloaded = ResponseCache(cache_dir=tmp_path / "cache", enabled=True)
    hit_single = reloaded.get("mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0})
    hit_c1 = reloaded.get("mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}, conversation=conv_1)
    hit_c2 = reloaded.get("mock", "m", "1.0", "ds", "0.1.0", "t1", "Same prompt", {"temperature": 0.0}, conversation=conv_2)
    assert hit_single is not None and hit_single.response == "single-ans"
    assert hit_c1 is not None and hit_c1.response == "partial answer"
    assert hit_c1.blocked_reason == "content_filter"
    assert hit_c1.conversation_sha256 == conversation_sha256(conv_1)
    assert hit_c2 is None


def test_execution_engine_cache_isolates_same_prompt_different_conversations(tmp_path: Path) -> None:
    cache = ResponseCache(cache_dir=tmp_path / "cache", enabled=True)
    adapter = _ConversationAwareStubAdapter()
    rec_1 = _make_record("t1", prompt="Shared fallback prompt", conversation=_sample_conversation(with_system=False, user_text="Alpha"))
    rec_2 = _make_record("t1", prompt="Shared fallback prompt", conversation=_sample_conversation(with_system=False, user_text="Beta"))

    engine = ExecutionEngine(adapter, ExecutionConfig(use_cache=True), cache=cache)
    out_1 = engine.execute_dataset(Dataset(name="ds", records=[rec_1], source_path="ds.jsonl"))
    out_2 = engine.execute_dataset(Dataset(name="ds", records=[rec_2], source_path="ds.jsonl"))
    out_1_repeat = engine.execute_dataset(Dataset(name="ds", records=[rec_1], source_path="ds.jsonl"))

    assert out_1.response_set.response_map["t1"] == "reply:Alpha"
    assert out_2.response_set.response_map["t1"] == "reply:Beta"
    assert out_1_repeat.response_set.response_map["t1"] == "reply:Alpha"
    assert len(adapter.calls) == 2
    assert cache.hits == 1


# ---------------------------------------------------------------------------
# 3. Refusals in every built-in adapter (zero requests sent)
# ---------------------------------------------------------------------------


def _build_all_builtin_adapters_with_spies() -> list[tuple[str, BaseModelAdapter, list[int]]]:
    """Instantiate every built-in adapter with a spy that counts any outbound/model call."""
    items: list[tuple[str, BaseModelAdapter, list[int]]] = []

    calls_oai: list[int] = []
    items.append((
        "openai_compatible",
        OpenAICompatibleAdapter(
            model_name="gpt-test",
            endpoint="http://127.0.0.1:9999/v1",
            api_key_env=None,
            transport_fn=lambda *a, **kw: (calls_oai.append(1), (200, {}, "{}"))[1],
        ),
        calls_oai,
    ))

    calls_ant: list[int] = []
    items.append((
        "anthropic",
        AnthropicAdapter(
            model_name="claude-test",
            endpoint="http://127.0.0.1:9999/v1",
            api_key_env=None,
            transport_fn=lambda *a, **kw: (calls_ant.append(1), (200, {}, "{}"))[1],
        ),
        calls_ant,
    ))

    calls_gem: list[int] = []
    items.append((
        "gemini",
        GeminiAdapter(
            model_name="gemini-test",
            endpoint="http://127.0.0.1:9999/v1beta",
            api_key_env=None,
            transport_fn=lambda *a, **kw: (calls_gem.append(1), (200, {}, "{}"))[1],
        ),
        calls_gem,
    ))

    calls_ollama: list[int] = []
    items.append((
        "ollama",
        OllamaAdapter(
            model_name="llama-test",
            endpoint="http://127.0.0.1:11434",
            transport_fn=lambda *a, **kw: (calls_ollama.append(1), {"response": "ok"})[1],
        ),
        calls_ollama,
    ))

    calls_hf: list[int] = []
    items.append((
        "huggingface_transformers",
        HuggingFaceAdapter(
            model_id="gpt2-test",
            pipeline_fn=lambda *a, **kw: (calls_hf.append(1), [{"generated_text": "ok"}])[1],
        ),
        calls_hf,
    ))

    calls_local: list[int] = []
    items.append((
        "local_callable",
        LocalCallableAdapter(
            model_name="fn-test",
            generate_fn=lambda prompt: (calls_local.append(1), "ok")[1],
        ),
        calls_local,
    ))

    calls_lookup: list[int] = []
    items.append((
        "local_lookup",
        DeterministicLookupAdapter(model_name="lookup-test", lookup_by_id={"conv_001": "ok"}),
        calls_lookup,
    ))

    calls_mock: list[int] = []
    items.append((
        "mock",
        MockModelProvider(model_name="mock-test"),
        calls_mock,
    ))

    return items


def test_every_builtin_adapter_refuses_multi_turn_before_any_call(tmp_path: Path) -> None:
    single = _make_record("single_001", prompt="Hello", conversation=None)
    multi = _make_record("conv_001", prompt="I want a refund.", conversation=_sample_conversation(with_system=False))
    mixed = Dataset(name="mixed", records=[single, multi], source_path="mixed.jsonl")

    for name, adapter, spy_calls in _build_all_builtin_adapters_with_spies():
        assert adapter.supports_conversation is False, name

        # 1) Direct generate_one refusal
        with pytest.raises(ConfigurationError, match="cannot send multi-turn conversations") as exc_info:
            adapter.generate_one(multi)
        assert exc_info.value.request_refused is True, name
        assert spy_calls == [], f"{name} made a call on generate_one"
        if isinstance(adapter, MockModelProvider):
            assert adapter.call_counts == {}

        # 2) Direct build_payload refusal on HTTP chat adapters
        if hasattr(adapter, "build_payload"):
            with pytest.raises(ConfigurationError, match="cannot send multi-turn conversations"):
                adapter.build_payload(multi)

        # 3) generate_responses preflight refuses mixed dataset before sending single_001
        with pytest.raises(ConfigurationError, match="conv_001"):
            adapter.generate_responses(mixed)
        assert spy_calls == [], f"{name} sent single_001 before refusing conv_001"
        if isinstance(adapter, MockModelProvider):
            assert adapter.call_counts == {}

        # 4) ExecutionEngine preflight refuses mixed dataset before sending single_001
        engine = ExecutionEngine(adapter, ExecutionConfig(use_cache=False))
        with pytest.raises(ConfigurationError, match="conv_001"):
            engine.execute_dataset(mixed)
        assert spy_calls == [], f"{name} sent single_001 through ExecutionEngine"

        # 5) ExperimentManager preflight refuses before creating any run folder
        exp_dir = tmp_path / f"exp_{name}"
        manager = ExperimentManager(exp_dir)
        with pytest.raises(ConfigurationError, match="conv_001"):
            manager.execute_and_record(mixed, adapter)
        assert spy_calls == [], f"{name} sent single_001 through ExperimentManager"
        assert not exp_dir.exists() or list(exp_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 4. System-prompt conflict refusal (run-level system prompt vs conversation system message)
# ---------------------------------------------------------------------------


def test_system_prompt_conflict_is_refused_rather_than_joined() -> None:
    adapter = _ConversationAwareStubAdapter(system_prompt="Global instruction.")
    no_sys_task = _make_record("c_ok", conversation=_sample_conversation(with_system=False))
    with_sys_task = _make_record("c_conflict", conversation=_sample_conversation(with_system=True))

    # Multi-turn without a system message succeeds when the adapter supports conversations.
    resp = adapter.generate_one(no_sys_task)
    assert resp.response == "reply:I want a refund."
    assert adapter.calls == ["c_ok"]

    # Multi-turn with its own system message is refused before any call.
    adapter.calls.clear()
    with pytest.raises(ConfigurationError, match="refuses the run rather than joining") as exc_info:
        adapter.generate_one(with_sys_task)
    assert exc_info.value.request_refused is True
    assert adapter.calls == []

    # Mixed dataset is refused up front so c_ok is never called either.
    mixed = Dataset(name="sys_mixed", records=[no_sys_task, with_sys_task], source_path="sys.jsonl")
    engine = ExecutionEngine(adapter, ExecutionConfig(use_cache=False))
    with pytest.raises(ConfigurationError, match="c_conflict"):
        engine.execute_dataset(mixed)
    assert adapter.calls == []


def test_builtin_adapter_with_system_prompt_flags_conflict_clearly() -> None:
    calls: list[int] = []
    adapter = OpenAICompatibleAdapter(
        model_name="gpt-test",
        endpoint="http://127.0.0.1:9999/v1",
        api_key_env=None,
        system_prompt="Be concise.",
        generation_config=GenerationConfig(temperature=0.0),
        transport_fn=lambda *a, **kw: (calls.append(1), (200, {}, "{}"))[1],
    )
    with_sys = _make_record("c_sys", conversation=_sample_conversation(with_system=True))
    with pytest.raises(ConfigurationError, match="Cannot combine a run-level system prompt"):
        adapter.generate_one(with_sys)
    assert calls == []


def test_cli_run_and_dry_run_refuse_multi_turn_and_system_prompt_conflict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds_path = _write_jsonl(
        tmp_path / "conv_tasks.jsonl",
        [
            {
                "id": "conv_sys",
                "category": "support",
                "prompt": "I want a refund.",
                "expected_answer": "Ask for the order number.",
                "metadata": {"conversation": _sample_conversation(with_system=True)},
            }
        ],
    )

    # 1) System prompt conflict caught even in --dry-run
    rc_conflict = cli_main([
        "run",
        "--dataset", str(ds_path),
        "--provider", "openai_compatible",
        "--model", "gpt-test",
        "--system-prompt", "Be concise.",
        "--dry-run",
    ])
    err_conflict = capsys.readouterr().err
    assert rc_conflict == 2
    assert "Cannot combine a run-level system prompt" in err_conflict
    assert "conv_sys" in err_conflict

    # 2) Unsupported multi-turn adapter caught in --dry-run and real run before creating experiments dir
    exp_dir = tmp_path / "experiments"
    rc_dry = cli_main([
        "run",
        "--dataset", str(ds_path),
        "--provider", "mock",
        "--model", "mock-test",
        "--experiments-dir", str(exp_dir),
        "--dry-run",
    ])
    err_dry = capsys.readouterr().err
    assert rc_dry == 2
    assert "cannot send multi-turn conversations" in err_dry

    rc_real = cli_main([
        "run",
        "--dataset", str(ds_path),
        "--provider", "mock",
        "--model", "mock-test",
        "--experiments-dir", str(exp_dir),
    ])
    err_real = capsys.readouterr().err
    assert rc_real == 2
    assert "cannot send multi-turn conversations" in err_real
    assert not exp_dir.exists()


def test_duck_typed_provider_single_turn_works_and_multi_turn_refused() -> None:
    class _DuckProvider:
        provider_name = "duck"
        model_name = "duck-1"
        model_version = "1.0"
        inference_config: dict[str, Any] = {}
        timeout_seconds = 5.0

        def __init__(self) -> None:
            self.calls = 0

        def generate_one(self, record: DatasetRecord) -> ResponseItem:
            self.calls += 1
            return ResponseItem(id=record.id, response="ok")

        def reproducibility_metadata(self) -> dict[str, Any]:
            return {"provider": self.provider_name, "model_name": self.model_name}

    duck = _DuckProvider()
    single_ds = Dataset(name="s", records=[_make_record("s1", conversation=None)], source_path="s.jsonl")
    out = ExecutionEngine(duck, ExecutionConfig(use_cache=False)).execute_dataset(single_ds)
    assert out.response_set.response_map == {"s1": "ok"}
    assert duck.calls == 1

    duck.calls = 0
    multi_ds = Dataset(
        name="m",
        records=[_make_record("m1", conversation=_sample_conversation(with_system=False))],
        source_path="m.jsonl",
    )
    with pytest.raises(ConfigurationError, match="cannot send multi-turn conversations"):
        ExecutionEngine(duck, ExecutionConfig(use_cache=False)).execute_dataset(multi_ds)
    assert duck.calls == 0
