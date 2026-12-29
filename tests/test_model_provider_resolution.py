import pytest

from kon.llm.models import ApiType, get_model


def test_get_model_prefers_provider_when_specified():
    copilot = get_model("gpt-6.2-sol", "github-copilot")
    openai = get_model("gpt-6.2-sol", "openai-codex")

    assert copilot is not None
    assert openai is not None
    assert copilot.provider == "github-copilot"
    assert openai.provider == "openai-codex"
    assert copilot.api != openai.api


def test_get_model_falls_back_to_id_lookup():
    model = get_model("glm-5.4")

    assert model is not None
    assert model.provider == "zhipu"
    assert model.context_window == 1000000
    assert model.max_tokens == 131072


def test_get_model_resolves_glm_5_3_flash():
    model = get_model("glm-5.3-flash", "zhipu")

    assert model is not None
    assert model.provider == "zhipu"
    assert model.supports_images is True
    assert model.context_window == 1000000


def test_get_model_resolves_deepseek_models():
    model = get_model("deepseek-flash", "deepseek")

    assert model is not None
    assert model.provider == "deepseek"
    assert model.context_window == 1000000
    assert model.max_tokens == 384000
    assert model.supports_images is True


def test_get_model_resolves_grok_4_7():
    model = get_model("grok-4.7", "xai")

    assert model is not None
    assert model.provider == "xai"
    assert model.api == ApiType.XAI_RESPONSES
    assert model.base_url == "https://api.x.ai/v1"
    assert model.max_tokens == 500000
    assert model.context_window == 500000
    assert model.supports_images is True
    assert model.supports_thinking is True


@pytest.mark.parametrize(
    ("model_id", "codex_context"),
    [
        ("gpt-6.3-astra", 272000),
        ("gpt-6.2-sol", 500000),
        ("gpt-6.1-terra", 500000),
        ("gpt-6-luna", 272000),
    ],
)
def test_get_model_resolves_gpt_6_models(model_id: str, codex_context: int):
    codex = get_model(model_id, "openai-codex")
    copilot = get_model(model_id, "github-copilot")

    assert codex is not None
    assert codex.api == ApiType.OPENAI_CODEX_RESPONSES
    assert codex.context_window == codex_context
    assert copilot is not None
    assert copilot.provider == "github-copilot"
    assert copilot.api == ApiType.GITHUB_COPILOT_RESPONSES
