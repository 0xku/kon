"""
Helpers for replaying history that another model or provider may have produced.

Thinking signatures and encrypted reasoning are only valid for the model that
created them, and each API has its own tool call ID format, so both need care
after the user switches models mid-session.
"""

import hashlib
import re
from collections.abc import Sequence

from ...core.types import AssistantMessage, Message, ThinkingContent
from ..base import BaseProvider

_INVALID_TOOL_CALL_ID_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


def is_from_other_model(message: AssistantMessage, provider: BaseProvider) -> bool:
    # Messages saved before the model was recorded are treated as native.
    if message.model is None:
        return False
    current = (provider.config.provider or provider.name, provider.config.model)
    return (message.provider, message.model) != current


def drop_foreign_thinking(messages: Sequence[Message], provider: BaseProvider) -> list[Message]:
    result: list[Message] = []
    for message in messages:
        if isinstance(message, AssistantMessage) and is_from_other_model(message, provider):
            content = [c for c in message.content if not isinstance(c, ThinkingContent)]
            message = message.model_copy(update={"content": content})
        result.append(message)
    return result


def portable_tool_call_id(tool_call_id: str, max_length: int = 64) -> str:
    """Return an ID every API accepts. Already valid IDs are returned unchanged."""
    cleaned = _INVALID_TOOL_CALL_ID_CHARS.sub("_", tool_call_id)
    if cleaned == tool_call_id and len(cleaned) <= max_length:
        return cleaned
    # Hash the original so IDs that only differ in the removed part stay distinct.
    digest = hashlib.sha256(tool_call_id.encode()).hexdigest()[:8]
    return f"{cleaned[: max_length - 9]}_{digest}"
