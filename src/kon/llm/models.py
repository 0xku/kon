"""
Manually maintained model catalog.

Add models here as needed. Each model defines its capabilities,
API type, and any special handling (e.g., vision fallback model).
"""
# TODO: should use something like https://github.com/anomalyco/models.dev in future

from dataclasses import dataclass
from enum import Enum

DEFAULT_MAX_TOKENS = 16384


class ApiType(Enum):
    OPENAI_COMPLETIONS = "openai-completions"
    OPENAI_RESPONSES = "openai-responses"
    OPENAI_CODEX_RESPONSES = "openai-codex-responses"
    XAI_RESPONSES = "xai-responses"
    ANTHROPIC_COPILOT = "anthropic-copilot"
    AZURE_AI_FOUNDRY = "azure-ai-foundry"
    GITHUB_COPILOT = "github-copilot"
    GITHUB_COPILOT_RESPONSES = "github-copilot-responses"


@dataclass
class Model:
    id: str  # Model ID (e.g., "glm-5.4", "claude-opus-5.6")
    provider: str  # "openai", "zhipu", "github-copilot", "openai-codex"
    api: ApiType  # Which API format to use
    base_url: str  # API endpoint
    max_tokens: int  # Max output tokens
    supports_images: bool  # Native vision support
    supports_thinking: bool  # Reasoning/thinking support
    context_window: int | None = None  # Max context (None = use config default)
    vision_model: str | None = None  # Fallback vision model if no native support
    # Levels the model accepts (None = use the provider's defaults)
    thinking_levels: tuple[str, ...] | None = None


_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_LOW_HIGH_MAX = ("low", "high", "max")

MODELS: dict[str, Model] = {
    # ZhiPu models
    "glm-5.4": Model(
        id="glm-5.4",
        provider="zhipu",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.z.ai/api/coding/paas/v4",
        max_tokens=131072,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_LOW_HIGH_MAX,
    ),
    "glm-5.3-flash": Model(
        id="glm-5.3-flash",
        provider="zhipu",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.z.ai/api/coding/paas/v4",
        max_tokens=131072,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_LOW_HIGH_MAX,
    ),
    # DeepSeek models (OpenAI-compatible Chat Completions API)
    "deepseek-flash": Model(
        id="deepseek-flash",
        provider="deepseek",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.deepseek.com",
        max_tokens=384000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=("none", *_LOW_HIGH_MAX),
    ),
    "deepseek-v4-pro": Model(
        id="deepseek-v4-pro",
        provider="deepseek",
        api=ApiType.OPENAI_COMPLETIONS,
        base_url="https://api.deepseek.com",
        max_tokens=384000,
        supports_images=False,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=("none", *_LOW_HIGH_MAX),
    ),
    # xAI models (Grok/X subscription OAuth via Responses API)
    "grok-4.7": Model(
        id="grok-4.7",
        provider="xai",
        api=ApiType.XAI_RESPONSES,
        base_url="https://api.x.ai/v1",
        max_tokens=500000,
        supports_images=True,
        supports_thinking=True,
        context_window=500000,
        thinking_levels=("low", "medium", "high", "xhigh"),
    ),
    # GitHub Copilot models - Claude (uses Anthropic Messages API for thinking support)
    "claude-opus-5.6-copilot": Model(
        id="claude-opus-5.6",
        provider="github-copilot",
        api=ApiType.ANTHROPIC_COPILOT,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "claude-sonnet-5.6-copilot": Model(
        id="claude-sonnet-5.6",
        provider="github-copilot",
        api=ApiType.ANTHROPIC_COPILOT,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "claude-haiku-5.5-copilot": Model(
        id="claude-haiku-5.5",
        provider="github-copilot",
        api=ApiType.ANTHROPIC_COPILOT,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=("none", *_EFFORT_LEVELS),
    ),
    # GitHub Copilot models - GPT (uses OpenAI Responses API; context is the input limit)
    "gpt-6.3-astra-copilot": Model(
        id="gpt-6.3-astra",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=922000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "gpt-6.2-sol-copilot": Model(
        id="gpt-6.2-sol",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=922000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "gpt-6.1-terra-copilot": Model(
        id="gpt-6.1-terra",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=922000,
        thinking_levels=("none", *_EFFORT_LEVELS),
    ),
    "gpt-6-luna-copilot": Model(
        id="gpt-6-luna",
        provider="github-copilot",
        api=ApiType.GITHUB_COPILOT_RESPONSES,
        base_url="https://api.individual.githubcopilot.com",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=922000,
        thinking_levels=("none", *_EFFORT_LEVELS),
    ),
    # OpenAI Codex OAuth models (ChatGPT Plus/Pro subscription)
    "gpt-6.3-astra": Model(
        id="gpt-6.3-astra",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=272000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "gpt-6.2-sol": Model(
        id="gpt-6.2-sol",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=500000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "gpt-6.1-terra": Model(
        id="gpt-6.1-terra",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=500000,
        thinking_levels=("none", *_EFFORT_LEVELS),
    ),
    "gpt-6-luna": Model(
        id="gpt-6-luna",
        provider="openai-codex",
        api=ApiType.OPENAI_CODEX_RESPONSES,
        base_url="https://chatgpt.com/backend-api",
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=272000,
        thinking_levels=("none", *_EFFORT_LEVELS),
    ),
    # Azure AI Foundry models (Anthropic via Azure)
    "claude-opus-5-6-azure": Model(
        id="claude-opus-5-6",
        provider="azure-ai-foundry",
        api=ApiType.AZURE_AI_FOUNDRY,
        base_url="",  # resolved from AZURE_AI_FOUNDRY_BASE_URL env var
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_EFFORT_LEVELS,
    ),
    "claude-sonnet-5-6-azure": Model(
        id="claude-sonnet-5-6",
        provider="azure-ai-foundry",
        api=ApiType.AZURE_AI_FOUNDRY,
        base_url="",  # resolved from AZURE_AI_FOUNDRY_BASE_URL env var
        max_tokens=128000,
        supports_images=True,
        supports_thinking=True,
        context_window=1000000,
        thinking_levels=_EFFORT_LEVELS,
    ),
}


def get_model(model_id: str, provider: str | None = None) -> Model | None:
    if provider:
        for model in MODELS.values():
            if model.id == model_id and model.provider == provider:
                return model

    direct = MODELS.get(model_id)
    if direct:
        return direct

    for model in MODELS.values():
        if model.id == model_id:
            return model

    return None


def get_all_models() -> list[Model]:
    return list(MODELS.values())


def get_models_by_provider(provider: str) -> list[Model]:
    return [m for m in MODELS.values() if m.provider == provider]


def get_max_tokens(model_id: str) -> int:
    model = MODELS.get(model_id)
    return model.max_tokens if model else DEFAULT_MAX_TOKENS
