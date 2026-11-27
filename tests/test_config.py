import pytest

from prompt_improver.config import ConfigError, load_settings

ENV_VARS = [
    "OPENAI_API_BASE", "LITELLM_API_KEY", "OPENAI_API_KEY",
    "JUDGE_MODEL", "COMBINER_MODEL", "TARGET_MODEL", "MODEL_CHOICES",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_missing_key_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(str(tmp_path / "missing.env"))


def test_settings_come_from_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "OPENAI_API_BASE=http://localhost:4000\nLITELLM_API_KEY=test-key\nMODEL_CHOICES=a, b\n",
        encoding="utf-8",
    )
    settings = load_settings(str(env))
    assert settings.base_url == "http://localhost:4000"
    assert settings.api_key == "test-key"
    assert settings.model_choices == ["a", "b"]


def test_openai_key_is_the_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    settings = load_settings(str(tmp_path / "missing.env"))
    assert settings.api_key == "openai-test-key"
    assert settings.base_url is None
