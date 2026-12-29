import pytest

from kon import config as kon_config
from kon.llm import resolve_provider_api_type
from kon.llm.models import ApiType
from kon.runtime import ConversationRuntime, default_base_url_for_api
from kon.session import Session


def test_resolve_provider_api_type_known_provider():
    assert resolve_provider_api_type("github-copilot") == ApiType.GITHUB_COPILOT
    assert resolve_provider_api_type("openai") == ApiType.OPENAI_COMPLETIONS
    assert resolve_provider_api_type("openrouter") == ApiType.OPENAI_COMPLETIONS
    assert resolve_provider_api_type("xai") == ApiType.XAI_RESPONSES


def test_resolve_provider_api_type_unknown_provider():
    try:
        resolve_provider_api_type("invalid-provider")
    except ValueError as exc:
        assert "Unknown provider 'invalid-provider'" in str(exc)
        assert "Valid providers:" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid provider")


def testdefault_base_url_for_api_openai_completions(monkeypatch):
    monkeypatch.setenv("KON_BASE_URL", "http://localhost:1234/v1")
    assert default_base_url_for_api(ApiType.OPENAI_COMPLETIONS) == "http://localhost:1234/v1"


def testdefault_base_url_for_api_non_openai_completions():
    assert default_base_url_for_api(ApiType.ANTHROPIC_COPILOT) is None


def test_default_base_url_for_openrouter(monkeypatch):
    monkeypatch.delenv("KON_BASE_URL", raising=False)

    assert (
        default_base_url_for_api(ApiType.OPENAI_COMPLETIONS, "openrouter")
        == "https://openrouter.ai/api/v1"
    )


def _runtime(
    monkeypatch,
    *,
    base_url: str | None = None,
    default_provider: str = "deepseek",
    default_base_url: str = "https://proxy.example.com/v1",
) -> ConversationRuntime:
    monkeypatch.setattr(kon_config.llm, "default_provider", default_provider)
    monkeypatch.setattr(kon_config.llm, "default_base_url", default_base_url)
    return ConversationRuntime(
        cwd="/test/project",
        model="deepseek-flash",
        model_provider=default_provider,
        api_key=None,
        base_url=base_url,
        thinking_level="none",
        tools=[],
    )


def test_non_default_provider_model_uses_its_own_base_url(monkeypatch):
    rt = _runtime(monkeypatch)

    _, url = rt._model_api_and_base_url("gpt-5.6-luna", "openai-codex")

    assert url == "https://chatgpt.com/backend-api"


def test_model_without_explicit_provider_resolves_own_provider_base_url(monkeypatch):
    rt = _runtime(monkeypatch)

    _, url = rt._model_api_and_base_url("gpt-5.6-sol", None)

    assert url == "https://chatgpt.com/backend-api"


def test_default_provider_keeps_config_base_url_override(monkeypatch):
    rt = _runtime(monkeypatch)

    _, url = rt._model_api_and_base_url("deepseek-flash", "deepseek")

    assert url == "https://proxy.example.com/v1"


def test_explicit_base_url_wins_over_model_default(monkeypatch):
    rt = _runtime(monkeypatch, base_url="http://localhost:11434/v1")

    _, url = rt._model_api_and_base_url("gpt-5.6-luna", "openai-codex")

    assert url == "http://localhost:11434/v1"


def test_openrouter_uses_provider_default_for_qualified_model(monkeypatch):
    rt = _runtime(monkeypatch, default_provider="openrouter", default_base_url="")

    api_type, url = rt._model_api_and_base_url("openrouter/free", "openrouter")

    assert api_type == ApiType.OPENAI_COMPLETIONS
    assert url == "https://openrouter.ai/api/v1"


def test_openrouter_does_not_route_colliding_model_id_to_catalog_provider(monkeypatch):
    rt = _runtime(monkeypatch, default_provider="openrouter", default_base_url="")

    api_type, url = rt._model_api_and_base_url("deepseek-flash", "openrouter")

    assert api_type == ApiType.OPENAI_COMPLETIONS
    assert url == "https://openrouter.ai/api/v1"


def test_openrouter_honors_explicit_base_url(monkeypatch):
    rt = _runtime(
        monkeypatch,
        base_url="https://openrouter-proxy.example.com/v1",
        default_provider="openrouter",
        default_base_url="",
    )

    _, url = rt._model_api_and_base_url("openrouter/free", "openrouter")

    assert url == "https://openrouter-proxy.example.com/v1"


@pytest.mark.parametrize(
    ("provider", "expected_url"),
    [
        ("openai", "https://api.openai.com/v1"),
        ("deepseek", "https://api.deepseek.com"),
        ("zhipu", "https://api.z.ai/api/coding/paas/v4"),
        ("openrouter", "https://openrouter.ai/api/v1"),
    ],
)
def test_unlisted_model_uses_provider_default(monkeypatch, provider, expected_url):
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    rt = _runtime(monkeypatch, default_provider=provider, default_base_url="")

    api_type, url = rt._model_api_and_base_url("unlisted-model", provider)

    assert api_type == ApiType.OPENAI_COMPLETIONS
    assert url == expected_url


def test_openai_uses_own_url_for_deepseek_model_id(monkeypatch):
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    rt = _runtime(monkeypatch, default_provider="openai", default_base_url="")

    api_type, url = rt._model_api_and_base_url("deepseek-flash", "openai")

    assert api_type == ApiType.OPENAI_COMPLETIONS
    assert url == "https://api.openai.com/v1"


def test_unlisted_model_base_url_override_order(monkeypatch):
    env_url = "https://env.example.com/v1"
    config_url = "https://config.example.com/v1"
    cli_url = "https://cli.example.com/v1"
    monkeypatch.setenv("KON_BASE_URL", env_url)

    rt = _runtime(monkeypatch, default_base_url="")
    assert rt._model_api_and_base_url("unlisted-model", "deepseek")[1] == env_url

    rt = _runtime(monkeypatch, default_base_url=config_url)
    assert rt._model_api_and_base_url("unlisted-model", "deepseek")[1] == config_url

    rt = _runtime(monkeypatch, default_base_url=config_url, base_url=cli_url)
    assert rt._model_api_and_base_url("unlisted-model", "deepseek")[1] == cli_url


def test_completions_without_provider_defaults_to_zhipu(monkeypatch):
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    url = default_base_url_for_api(ApiType.OPENAI_COMPLETIONS)
    assert url == "https://api.z.ai/api/coding/paas/v4"


def _endpoint(rt: ConversationRuntime) -> tuple[str | None, str | None, str]:
    assert rt.provider is not None
    client = rt.provider._client  # type: ignore[attr-defined]
    return rt.provider.config.provider, client.api_key, str(client.base_url).rstrip("/")


@pytest.fixture
def isolated_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr("kon.session.Session.get_sessions_dir", lambda cwd: tmp_path)
    monkeypatch.delenv("KON_BASE_URL", raising=False)
    for name in ("OPENAI", "DEEPSEEK", "ZAI", "OPENROUTER"):
        monkeypatch.setenv(f"{name}_API_KEY", f"{name.lower()}-key")


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("openai", "deepseek-flash", ("openai", "openai-key", "https://api.openai.com/v1")),
        (
            "openrouter",
            "deepseek-flash",
            ("openrouter", "openrouter-key", "https://openrouter.ai/api/v1"),
        ),
        ("deepseek", "unlisted", ("deepseek", "deepseek-key", "https://api.deepseek.com")),
    ],
)
def test_provider_survives_new_and_resumed_sessions(
    monkeypatch, isolated_sessions, provider, model, expected
):
    rt = _runtime(monkeypatch, default_provider=provider, default_base_url="")
    rt.model = model
    rt.initialize()
    assert _endpoint(rt) == expected
    assert rt.session is not None and rt.session.model is not None
    assert rt.session.model[0] == provider

    session = rt.new_session()
    assert session.model is not None and session.model[0] == provider
    session.ensure_persisted()

    resumed = _runtime(monkeypatch, default_provider="zhipu", default_base_url="")
    resumed.initialize(resume_session=session.id)
    assert _endpoint(resumed) == expected


def test_load_session_rebuilds_client_for_different_provider(monkeypatch, isolated_sessions):
    saved = Session.create(
        "/test/project", provider="openai", model_id="deepseek-flash", thinking_level="high"
    )
    saved.append_model_change("openai", "deepseek-flash", "https://api.openai.com/v1")
    saved.ensure_persisted()
    assert saved.session_file is not None

    rt = _runtime(monkeypatch, default_provider="deepseek", default_base_url="")
    rt.initialize()
    rt.load_session(saved.session_file)

    assert _endpoint(rt) == ("openai", "openai-key", "https://api.openai.com/v1")
    first = rt.provider
    rt.load_session(saved.session_file)
    assert rt.provider is first
