from collections.abc import AsyncIterator
from typing import Any

import pytest

from kon.core.types import (
    AssistantMessage,
    Message,
    TextContent,
    ThinkingContent,
    ThinkPart,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from kon.llm.base import LLMStream, ProviderConfig, closest_thinking_level
from kon.llm.providers.anthropic import AnthropicProvider
from kon.llm.providers.openai_codex_responses import OpenAICodexResponsesProvider
from kon.llm.providers.openai_completions import OpenAICompletionsProvider
from kon.llm.providers.replay import portable_tool_call_id
from kon.turn import _TurnRunner

REASONING = '{"type": "reasoning", "id": "rs_1", "encrypted_content": "x", "summary": []}'


def _history(provider: str, model: str, signature: str, tool_id: str) -> list[Message]:
    return [
        UserMessage(content="hi"),
        AssistantMessage(
            content=[
                ThinkingContent(thinking="hmm", signature=signature),
                TextContent(text="reading"),
                ToolCall(id=tool_id, name="read", arguments={}),
            ],
            provider=provider,
            model=model,
        ),
        ToolResultMessage(
            tool_call_id=tool_id, tool_name="read", content=[TextContent(text="data")]
        ),
    ]


def _codex(model: str) -> OpenAICodexResponsesProvider:
    return OpenAICodexResponsesProvider(ProviderConfig(model=model, provider="openai-codex"))


def test_responses_replays_own_reasoning_and_item_ids():
    messages = _history("openai-codex", "gpt-6.2-sol", REASONING, "call_1|fc_1")

    items = _codex("gpt-6.2-sol")._build_input(messages, None)

    assert any(item.get("type") == "reasoning" for item in items)
    call = next(item for item in items if item.get("type") == "function_call")
    assert (call["id"], call["call_id"]) == ("fc_1", "call_1")


def test_responses_drops_reasoning_and_item_ids_after_model_switch():
    messages = _history("openai-codex", "gpt-6.2-sol", REASONING, "call_1|fc_1")

    items = _codex("gpt-6-luna")._build_input(messages, None)

    assert not any(item.get("type") == "reasoning" for item in items)
    call = next(item for item in items if item.get("type") == "function_call")
    assert "id" not in call
    assert call["call_id"] == "call_1"


def test_anthropic_accepts_history_from_responses_api():
    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.config = ProviderConfig(model="claude-opus-5.6", provider="anthropic")
    messages = _history("openai-codex", "gpt-6.2-sol", REASONING, "call_1|fc_1")

    converted = provider._convert_messages(messages)

    blocks = converted[1]["content"]
    assert isinstance(blocks, list)
    assert [block["type"] for block in blocks] == ["text", "tool_use"]  # type: ignore[index]
    results = converted[2]["content"]
    assert isinstance(results, list)
    expected = portable_tool_call_id("call_1|fc_1")
    assert blocks[1]["id"] == results[0]["tool_use_id"] == expected  # type: ignore[index]
    assert "|" not in expected


def test_deepseek_history_from_other_model_has_empty_reasoning_content():
    provider = OpenAICompletionsProvider(
        ProviderConfig(
            api_key="k",
            model="deepseek-flash",
            provider="deepseek",
            base_url="https://api.deepseek.com",
        )
    )
    messages = _history("anthropic", "claude-opus-5.6", "sig", "toolu_1")

    converted = provider._convert_messages(messages, None, provider._compat)

    assistant = next(m for m in converted if m["role"] == "assistant")
    assert assistant.get("reasoning_content") == ""


def test_portable_tool_call_id_keeps_valid_ids_and_stays_unique():
    assert portable_tool_call_id("toolu_1") == "toolu_1"
    first = portable_tool_call_id("call_1|" + "a" * 80)
    second = portable_tool_call_id("call_1|" + "a" * 80 + "b")
    assert first != second
    assert max(len(first), len(second)) <= 64


def test_thinking_levels_follow_the_configured_model():
    provider = _codex("gpt-6.2-sol")
    assert "none" not in provider.thinking_levels
    provider.config.model = "gpt-6-luna"
    assert "none" in provider.thinking_levels


def test_closest_thinking_level():
    assert closest_thinking_level("none", ["low", "high", "max"]) == "low"
    assert closest_thinking_level("medium", ["low", "high", "max"]) == "high"
    assert closest_thinking_level("ultra", ["low", "high", "max"]) == "max"
    assert closest_thinking_level("high", ["low", "high", "max"]) == "high"


def test_turn_keeps_each_signed_thinking_block_separate():
    runner = _TurnRunner(_codex("gpt-6.2-sol"), [], [], None, 0, None, None)

    for part in (
        ThinkPart(think="first"),
        ThinkPart(think="", signature="sig-1"),
        ThinkPart(think="", signature="sig-2"),
    ):
        runner._on_think_part(part.think, part.signature)

    assert runner._content == [
        ThinkingContent(thinking="first", signature="sig-1"),
        ThinkingContent(thinking="", signature="sig-2"),
    ]


@pytest.mark.asyncio
async def test_codex_turn_is_replayed_exactly_as_received():
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "x"}

    def message(text: str, phase: str) -> dict[str, Any]:
        content = [{"type": "output_text", "text": text, "annotations": []}]
        return {
            "type": "message",
            "role": "assistant",
            "content": content,
            "status": "completed",
            "phase": phase,
        }

    items = [reasoning, message("Checking.", "commentary"), message("Done.", "final_answer")]

    async def events() -> AsyncIterator[dict[str, Any]]:
        for item in items:
            if item["type"] == "message":
                text = item["content"][0]["text"]
                yield {"type": "response.output_text.delta", "delta": text}
            yield {"type": "response.output_item.done", "item": item}

    provider = _codex("gpt-6.2-sol")
    runner = _TurnRunner(provider, [], [], None, 0, None, None)
    async for part in provider._process_codex_events(events(), LLMStream()):
        runner._handle_chunk(part)
    reply = AssistantMessage(content=runner._content, provider="openai-codex", model="gpt-6.2-sol")

    assert provider._build_input([reply], None) == items
    assert [provider._response_item_for_cache(item) for item in items] == items

    # Another model gets the text only.
    other = _codex("gpt-6-luna")._build_input([reply], None)
    assert [item["type"] for item in other] == ["message", "message"]
    assert all("phase" not in item for item in other)
