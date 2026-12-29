"""
Per-model capability registry for Anthropic Messages API.

Encodes facts about each Claude model in one place instead of scattering
substring matching across provider code. Inspired by pi-mono's
`models.generated.ts` + `compat.forceAdaptiveThinking` pattern.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Default thinking budgets (tokens) for non-adaptive models.
# These match pi-mono's `adjustMaxTokensForThinking` defaults.
DEFAULT_THINKING_BUDGETS: dict[str, int] = {
    "none": 0,
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 16384,  # non-adaptive models clamp xhigh down to high
}

# Default level -> effort mapping for adaptive models that don't specify their own.
DEFAULT_EFFORT_MAP: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}


@dataclass(frozen=True)
class AnthropicCapabilities:
    # If True, the model uses Anthropic's adaptive thinking
    # (`thinking={type:"adaptive"}` + `output_config.effort`) instead of
    # budget-based thinking.
    adaptive_thinking: bool = False

    # For adaptive models, how each Kon thinking level maps to the model's
    # effort vocabulary. Claude 4.6 has no "xhigh"; 4.7 and later do.
    effort_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_EFFORT_MAP))

    # For non-adaptive thinking models, custom per-level token budgets.
    thinking_budgets: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_THINKING_BUDGETS)
    )

    # Non-adaptive thinking models need the interleaved-thinking beta header
    # to use thinking between tool calls. Adaptive models include it natively.
    supports_interleaved_thinking_beta: bool = False

    # Most Claude 5.x models always think and reject `thinking: disabled`.
    can_disable_thinking: bool = True

    # Claude 4.7 and later reject non-default sampling parameters.
    supports_temperature: bool = True


_CLAUDE_4_6 = AnthropicCapabilities(
    adaptive_thinking=True,
    effort_map={
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "max",  # Claude 4.6 goes straight from "high" to "max"
        "max": "max",
    },
)

_ADAPTIVE_EFFORT_MAP: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}

# Claude 4.7 and later
_ADAPTIVE = AnthropicCapabilities(
    adaptive_thinking=True, effort_map=_ADAPTIVE_EFFORT_MAP, supports_temperature=False
)
_ALWAYS_THINKING = AnthropicCapabilities(
    adaptive_thinking=True,
    effort_map=_ADAPTIVE_EFFORT_MAP,
    supports_temperature=False,
    can_disable_thinking=False,
)

_LEGACY_THINKING = AnthropicCapabilities(
    adaptive_thinking=False, supports_interleaved_thinking_beta=True
)


# Minor versions are at most two digits, which keeps date suffixes
# (claude-sonnet-4-20250514) from being read as one.
_MODEL_VERSION = re.compile(r"(opus|sonnet|haiku|fable|mythos)-(\d{1,2})(?:-(\d{1,2}))?(?!\d)")

# Claude 5.x models that still accept `thinking: disabled`.
_CAN_DISABLE_THINKING = {("opus", 5, 0), ("sonnet", 5, 0), ("haiku", 5, 5)}


def lookup_capabilities(model_id: str) -> AnthropicCapabilities:
    """Look up the capability profile for an Anthropic model.

    Newer versions than we know about get the profile of the latest models.
    Anything without a recognizable version falls back to the legacy
    (budget-based) thinking profile.
    """
    match = _MODEL_VERSION.search(model_id.lower().replace(".", "-"))
    if match is None:
        return _LEGACY_THINKING
    family, major, minor = match[1], int(match[2]), int(match[3] or 0)
    if (major, minor) < (4, 6):
        return _LEGACY_THINKING
    if (major, minor) == (4, 6):
        return _CLAUDE_4_6
    if major == 4 or (family, major, minor) in _CAN_DISABLE_THINKING:
        return _ADAPTIVE
    return _ALWAYS_THINKING


def supports_adaptive_thinking(model_id: str) -> bool:
    """Backwards-compatible helper used by existing callers/tests."""
    return lookup_capabilities(model_id).adaptive_thinking
