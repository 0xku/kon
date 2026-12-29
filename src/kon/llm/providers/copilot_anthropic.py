"""
GitHub Copilot Anthropic provider.

Uses Anthropic Messages API format with Copilot OAuth authentication.
This enables extended thinking for Claude models via Copilot.
"""

from anthropic import AsyncAnthropic

from ...core.types import Message, ToolDefinition
from ..base import BaseProvider, LLMStream, ProviderConfig
from ..oauth import COPILOT_HEADERS, get_base_url_from_token, get_valid_token, load_credentials
from .anthropic import AnthropicProvider
from .github_copilot_headers import build_copilot_dynamic_headers


class CopilotAnthropicProvider(AnthropicProvider):
    """
    GitHub Copilot provider for Claude using Anthropic Messages API.

    Uses Copilot OAuth token and /v1/messages endpoint to access
    Claude models with full extended thinking support.
    """

    name = "github-copilot-anthropic"
    default_thinking_levels: list[str] = ["none", "minimal", "low", "medium", "high", "xhigh"]  # noqa: RUF012

    def __init__(self, config: ProviderConfig):
        # Skip AnthropicProvider.__init__ since we need custom client setup
        BaseProvider.__init__(self, config)
        self._client: AsyncAnthropic | None = None
        self._current_token: str | None = None

    async def _ensure_client(self, messages: list[Message]) -> AsyncAnthropic:
        token = await get_valid_token()
        if not token:
            raise RuntimeError("Not logged in to GitHub Copilot. Use /login to authenticate.")

        self._current_token = token
        creds = load_credentials()
        base_url = get_base_url_from_token(token, creds.enterprise_domain if creds else None)
        dynamic_headers = build_copilot_dynamic_headers(messages)
        self._client = AsyncAnthropic(
            api_key=token,
            base_url=base_url,
            default_headers={
                **COPILOT_HEADERS,
                **dynamic_headers,
                "Authorization": f"Bearer {token}",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
            },
        )

        return self._client

    async def stream(
        self,
        messages: list[Message],
        *,
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMStream:
        self._client = await self._ensure_client(messages)

        create_kwargs = self._build_create_kwargs(
            messages, system_prompt, tools, temperature, max_tokens
        )
        # The interleaved-thinking beta header is already set on the client.
        create_kwargs.pop("extra_headers", None)

        response = await self._client.messages.stream(**create_kwargs).__aenter__()
        llm_stream = LLMStream()
        llm_stream.set_iterator(self._process_stream(response, llm_stream))
        return llm_stream
