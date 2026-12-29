from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import config as kon_config
from .context import Context
from .core.compaction import fit_output_tokens, generate_summary, summary_max_tokens
from .core.handoff import generate_handoff_prompt
from .core.types import AssistantMessage, TextContent, UserMessage
from .llm import (
    PROVIDER_API_BY_NAME,
    ApiType,
    BaseProvider,
    Model,
    ProviderConfig,
    get_max_tokens,
    get_model,
    get_provider_class,
    resolve_provider_api_type,
)
from .llm.base import AuthMode, closest_thinking_level
from .loop import Agent, build_system_prompt
from .session import CustomMessageEntry, MessageEntry, Session
from .tools import BaseTool


def default_base_url_for_api(api_type: ApiType, provider: str | None = None) -> str | None:
    if api_type == ApiType.OPENAI_COMPLETIONS:
        defaults = {
            "openai": "https://api.openai.com/v1",
            "deepseek": "https://api.deepseek.com",
            "zhipu": "https://api.z.ai/api/coding/paas/v4",
            "openrouter": "https://openrouter.ai/api/v1",
        }
        default_url = defaults.get(provider or "", defaults["zhipu"])
        return os.environ.get("KON_BASE_URL", default_url)
    return None


def _catalog_model(model: str, provider: str | None) -> Model | None:
    # An explicit provider is authoritative. A model ID may collide with a
    # catalog entry owned by another provider (for example, routing
    # `deepseek-flash` through OpenRouter).
    model_info = get_model(model, provider)
    if provider is not None and model_info is not None and model_info.provider != provider:
        return None
    return model_info


def create_provider(api_type: ApiType, config: ProviderConfig) -> BaseProvider:
    return get_provider_class(api_type)(config)


@dataclass
class RuntimeInitResult:
    provider_error: str | None = None


@dataclass
class CompactionResult:
    tokens_before: int


@dataclass
class HandoffResult:
    prompt: str
    source_session: Session
    new_session: Session


@dataclass
class TreeNavigationResult:
    editor_text: str | None = None


class ConversationRuntime:
    def __init__(
        self,
        *,
        cwd: str,
        model: str,
        model_provider: str | None,
        api_key: str | None,
        base_url: str | None,
        thinking_level: str,
        tools: list[BaseTool],
        openai_compat_auth_mode: AuthMode = "auto",
        anthropic_compat_auth_mode: AuthMode = "auto",
        context_window: int | None = None,
    ) -> None:
        self.cwd = cwd
        self.model = model
        self.model_provider = model_provider
        self.api_key = api_key
        # Keep the explicit CLI override separate from resolved model/session URLs.
        # It intentionally wins for every provider selected during this runtime.
        self.explicit_base_url = base_url
        self.thinking_level = thinking_level
        self.tools = tools
        self.openai_compat_auth_mode: AuthMode = openai_compat_auth_mode
        self.anthropic_compat_auth_mode: AuthMode = anthropic_compat_auth_mode
        # Explicit CLI override. Per-run only; wins over the model catalog.
        self.context_window = context_window

        self.provider: BaseProvider | None = None
        self.session: Session | None = None
        self.agent: Agent | None = None
        self.context: Context | None = None

    def resolve_system_prompt(
        self, session: Session | None = None, context: Context | None = None
    ) -> str:
        return (session.system_prompt if session else None) or build_system_prompt(
            self.cwd, context=context, tools=self.tools
        )

    def _provider_config(
        self,
        *,
        model: str,
        provider: str | None,
        base_url: str | None,
        thinking_level: str | None = None,
        session_id: str | None = None,
    ) -> ProviderConfig:
        return ProviderConfig(
            api_key=self.api_key,
            base_url=base_url,
            model=model,
            max_tokens=get_max_tokens(model),
            thinking_level=thinking_level or self.thinking_level,
            provider=provider,
            session_id=session_id,
            openai_compat_auth_mode=self.openai_compat_auth_mode,
            anthropic_compat_auth_mode=self.anthropic_compat_auth_mode,
        )

    def _model_api_and_base_url(
        self, model: str, provider: str | None
    ) -> tuple[ApiType, str | None]:
        model_info = _catalog_model(model, provider)

        # `default_base_url` is an override for the configured default provider
        # only. When a different provider is in effect (e.g. a catalog model
        # whose provider differs from the default was selected), use that
        # model's own endpoint instead of routing requests to the default
        # provider's host.
        effective_provider = (
            model_info.provider
            if model_info is not None
            else provider or kon_config.llm.default_provider
        )
        config_override = (
            (kon_config.llm.default_base_url or None)
            if effective_provider == kon_config.llm.default_provider
            else None
        )

        if model_info:
            return (
                model_info.api,
                self.explicit_base_url or config_override or model_info.base_url,
            )
        api_type = resolve_provider_api_type(effective_provider)
        return (
            api_type,
            self.explicit_base_url
            or config_override
            or default_base_url_for_api(api_type, effective_provider),
        )

    def _new_agent(
        self, provider: BaseProvider, session: Session, context: Context | None = None
    ) -> Agent:
        context = context or Context.load(self.cwd)
        return Agent(
            provider=provider,
            tools=self.tools,
            session=session,
            cwd=self.cwd,
            context=context,
            system_prompt=self.resolve_system_prompt(session, context=context),
        )

    def initialize(
        self, *, resume_session: str | None = None, continue_recent: bool = False
    ) -> RuntimeInitResult:
        session: Session | None = None
        context = Context.load(self.cwd)
        self.context = context
        model = self.model
        model_provider = self.model_provider
        session_base_url: str | None = None
        thinking_level = self.thinking_level

        if resume_session:
            session = Session.continue_by_id(self.cwd, resume_session)
            if session.entries:
                model_info = session.model
                if model_info:
                    model_provider, model, session_base_url = model_info
                thinking_level = session.thinking_level
        elif continue_recent:
            session = Session.continue_recent(
                self.cwd,
                provider=model_provider,
                model_id=model,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
            )
            if session.entries:
                model_info = session.model
                if model_info:
                    model_provider, model, session_base_url = model_info
                thinking_level = session.thinking_level

        api_type, resolved_base_url = self._model_api_and_base_url(model, model_provider)
        effective_base_url = self.explicit_base_url or session_base_url or resolved_base_url
        provider_config = self._provider_config(
            model=model,
            provider=model_provider,
            base_url=effective_base_url,
            thinking_level=thinking_level,
            session_id=session.id if session else None,
        )

        provider: BaseProvider | None = None
        provider_error: str | None = None
        try:
            provider = create_provider(api_type, provider_config)
        except ValueError as e:
            provider_error = str(e)

        if provider:
            valid_levels = provider.thinking_levels
            if thinking_level not in valid_levels:
                thinking_level = (
                    closest_thinking_level(thinking_level, valid_levels)
                    if valid_levels
                    else "high"
                )
                provider.set_thinking_level(thinking_level)

        if not continue_recent and not resume_session:
            selected_model = _catalog_model(model, model_provider)
            model_provider = (
                selected_model.provider
                if selected_model
                else (model_provider or (provider.name if provider else None))
            )
            session = Session.create(
                self.cwd,
                provider=model_provider,
                model_id=model,
                thinking_level=thinking_level,
                system_prompt=self.resolve_system_prompt(None, context=context),
                tools=[t.name for t in self.tools],
            )
            if model_provider:
                session.append_model_change(model_provider, model, effective_base_url)

        self.model = model
        self.model_provider = model_provider
        self.thinking_level = thinking_level
        self.provider = provider
        self.session = session
        self.agent = self._new_agent(provider, session, context) if provider and session else None
        self._sync_provider_session_id()

        return RuntimeInitResult(provider_error=provider_error)

    def _sync_provider_session_id(self) -> None:
        if self.provider and self.session:
            self.provider.config.session_id = self.session.id

    def _current_provider_api_type(self) -> ApiType | None:
        if self.provider is None:
            return None
        if (model_info := _catalog_model(self.model, self.model_provider)) is not None:
            return model_info.api
        try:
            return resolve_provider_api_type(self.model_provider)
        except ValueError:
            return ApiType.OPENAI_COMPLETIONS

    def _endpoint_changed(
        self, current: BaseProvider, target_provider: str | None, target_base_url: str | None
    ) -> bool:
        # Clients bind their API key and URL at construction, so updating the
        # config of an existing provider does not redirect its requests.
        current_provider = current.config.provider or self.model_provider
        if current_provider not in PROVIDER_API_BY_NAME:
            return False
        return current_provider != target_provider or (current.config.base_url or "").rstrip(
            "/"
        ) != (target_base_url or "").rstrip("/")

    def create_session(self) -> Session:
        selected_model = _catalog_model(self.model, self.model_provider)
        model_provider = (
            selected_model.provider
            if selected_model
            else (self.model_provider or (self.provider.name if self.provider else "openai"))
        )
        model_base_url = self.provider.config.base_url if self.provider else None
        if model_base_url is None and selected_model:
            _, model_base_url = self._model_api_and_base_url(
                selected_model.id, selected_model.provider
            )

        session = Session.create(
            self.cwd,
            provider=model_provider,
            model_id=self.model,
            thinking_level=self.thinking_level,
            system_prompt=self.resolve_system_prompt(),
            tools=[t.name for t in self.tools],
        )
        session.append_model_change(model_provider, self.model, model_base_url)
        return session

    def new_session(self, *, reload_context: bool = False) -> Session:
        session = self.create_session()
        self.session = session
        self.model_provider = session.model[0] if session.model else self.model_provider
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = session
            if reload_context:
                self.agent.reload_context()
        elif self.provider is not None:
            self.agent = self._new_agent(self.provider, session)
        return session

    def switch_model(self, model: Model) -> None:
        current_api_type = self._current_provider_api_type()
        current_provider = (
            self.provider.config.provider or self.model_provider
            if self.provider
            else self.model_provider
        )
        target_api_type, target_base_url = self._model_api_and_base_url(model.id, model.provider)
        current_base_url = self.provider.config.base_url if self.provider else None
        base_url_changed = (current_base_url or "").rstrip("/") != (target_base_url or "").rstrip(
            "/"
        )
        provider_changed = current_provider != model.provider
        replacement_provider: BaseProvider | None = None

        if target_api_type != current_api_type or provider_changed or base_url_changed:
            provider_config = self._provider_config(
                model=model.id,
                provider=model.provider,
                base_url=target_base_url,
                session_id=self.session.id if self.session else None,
            )
            replacement_provider = create_provider(target_api_type, provider_config)

        if replacement_provider is not None:
            self.provider = replacement_provider
        elif self.provider:
            self.provider.config.model = model.id
            self.provider.config.base_url = target_base_url
            self.provider.config.max_tokens = get_max_tokens(model.id)
            self.provider.config.provider = model.provider

        self.model = model.id
        self.model_provider = model.provider

        if self.session:
            self.session.set_model(model.provider, model.id, target_base_url)
        if self.provider and self.provider.thinking_levels:
            level = closest_thinking_level(self.thinking_level, self.provider.thinking_levels)
            if level != self.thinking_level:
                self.set_thinking_level(level)
        if self.agent and self.provider:
            self.agent.provider = self.provider

    def set_thinking_level(self, level: str) -> None:
        if self.provider is None:
            return
        self.provider.set_thinking_level(level)
        self.thinking_level = level
        if self.session:
            self.session.set_thinking_level(level)

    def load_session(self, session_path: str | Path) -> Session:
        session = Session.load(session_path)
        model = self.model
        model_provider = self.model_provider
        provider = self.provider
        thinking_level = session.thinking_level

        model_info = session.model
        if model_info:
            model_provider, model, session_base_url = model_info
            if provider is not None and model_provider not in PROVIDER_API_BY_NAME:
                # Nothing to resolve for an unrecognized provider; keep the current one.
                restored_base_url = (
                    self.explicit_base_url or session_base_url or provider.config.base_url
                )
            else:
                api_type, resolved_base_url = self._model_api_and_base_url(model, model_provider)
                restored_base_url = self.explicit_base_url or session_base_url or resolved_base_url
                if (
                    provider is None
                    or api_type != self._current_provider_api_type()
                    or self._endpoint_changed(provider, model_provider, restored_base_url)
                ):
                    provider_config = self._provider_config(
                        model=model,
                        provider=model_provider,
                        base_url=restored_base_url,
                        thinking_level=thinking_level,
                        session_id=session.id,
                    )
                    provider = create_provider(api_type, provider_config)
        else:
            restored_base_url = None

        if provider:
            valid_levels = provider.thinking_levels
            if valid_levels and thinking_level not in valid_levels:
                thinking_level = closest_thinking_level(thinking_level, valid_levels)

        # Commit only after all provider construction/validation above has succeeded.
        self.session = session
        self.model = model
        self.model_provider = model_provider
        self.thinking_level = thinking_level
        self.provider = provider

        if model_info and self.provider:
            self.provider.config.model = model
            if restored_base_url:
                self.provider.config.base_url = restored_base_url
            self.provider.config.max_tokens = get_max_tokens(model)
            self.provider.config.provider = model_provider
            self.provider.config.session_id = session.id

        if self.provider:
            self.provider.set_thinking_level(thinking_level)
            self.agent = self._new_agent(self.provider, session)
        elif self.agent is not None:
            self.agent.session = session

        return session

    def navigate_tree(self, entry_id: str) -> TreeNavigationResult:
        if self.session is None:
            raise RuntimeError("Agent not initialized")
        entry = self.session.get_entry(entry_id)
        if entry is None:
            raise ValueError(f"Entry not found: {entry_id}")

        editor_text: str | None = None
        if isinstance(entry, MessageEntry) and isinstance(entry.message, UserMessage):
            self.session.move_to(entry.parent_id)
            content = entry.message.content
            if isinstance(content, str):
                editor_text = content
            else:
                editor_text = "".join(
                    part.text for part in content if isinstance(part, TextContent)
                )
        elif isinstance(entry, CustomMessageEntry):
            self.session.move_to(entry.parent_id)
            editor_text = entry.content
        else:
            self.session.move_to(entry_id)

        if self.agent is not None:
            self.agent.session = self.session
        self._sync_provider_session_id()
        return TreeNavigationResult(editor_text=editor_text)

    def prepare_for_run(self) -> Agent | None:
        if self.provider is None or self.session is None:
            return None
        if self.agent is None:
            self.agent = self._new_agent(self.provider, self.session)

        model_info = get_model(self.model, self.model_provider)
        self.agent.provider = self.provider
        self.agent.session = self.session
        self.agent.tools = self.tools
        model_context_window = model_info.context_window if model_info else None
        self.agent.config.context_window = (
            self.context_window if self.context_window is not None else model_context_window
        )
        self.provider.config.max_tokens = fit_output_tokens(
            self.agent.config.context_window or kon_config.agent.default_context_window,
            get_max_tokens(self.model),
            kon_config.compaction.buffer_tokens,
        )
        self.agent.config.max_output_tokens = model_info.max_tokens if model_info else None
        return self.agent

    def reload_context(self) -> None:
        if self.agent is not None:
            self.agent.reload_context()
            self.context = self.agent.context
        else:
            self.context = Context.load(self.cwd)

    def latest_assistant_usage_tokens(self) -> int:
        if self.session is None:
            return 0
        for entry in reversed(self.session.active_entries):
            if isinstance(entry, MessageEntry) and isinstance(entry.message, AssistantMessage):
                usage = entry.message.usage
                if usage is None:
                    continue
                return (
                    usage.input_tokens
                    + usage.output_tokens
                    + usage.cache_read_tokens
                    + usage.cache_write_tokens
                )
        return 0

    async def compact_now(self) -> CompactionResult:
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        tokens_before = self.latest_assistant_usage_tokens()
        context_window = (
            self.context_window
            or self.agent.config.context_window
            or kon_config.agent.default_context_window
        )
        summary = await generate_summary(
            self.session.all_messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            max_tokens=summary_max_tokens(
                context_window, tokens_before, self.provider.config.max_tokens
            ),
        )
        self.session.append_compaction(
            summary=summary,
            first_kept_entry_id=self.session.leaf_id or "",
            tokens_before=tokens_before,
        )
        return CompactionResult(tokens_before=tokens_before)

    async def create_handoff(self, query: str) -> HandoffResult:
        if self.provider is None or self.session is None or self.agent is None:
            raise RuntimeError("Agent not initialized")

        source_session = self.session
        prompt = await generate_handoff_prompt(
            source_session.all_messages,
            self.provider,
            system_prompt=self.agent.system_prompt,
            query=query,
        )

        source_session_id = source_session.id
        new_session = self.create_session()
        new_session.append_custom_message(
            "handoff_backlink",
            f"Handoff from {source_session_id[:8]}",
            display=False,
            details={"target_session_id": source_session_id, "query": query},
        )
        source_session.append_custom_message(
            "handoff_forward_link",
            f"Handoff to {new_session.id[:8]}",
            display=False,
            details={"target_session_id": new_session.id, "query": query},
        )

        new_session.ensure_persisted()
        source_session.ensure_persisted()

        self.session = new_session
        self._sync_provider_session_id()
        if self.agent is not None:
            self.agent.session = new_session

        return HandoffResult(prompt=prompt, source_session=source_session, new_session=new_session)
