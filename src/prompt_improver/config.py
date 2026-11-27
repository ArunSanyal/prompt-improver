"""Runtime settings, read from environment variables (optionally via a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Generic fallbacks, used only when the matching environment variable is unset.
# Set TARGET_MODEL, JUDGE_MODEL and COMBINER_MODEL to names your endpoint serves.
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_JUDGE_MODEL = DEFAULT_MODEL
DEFAULT_COMBINER_MODEL = DEFAULT_MODEL
DEFAULT_TARGET_MODEL = DEFAULT_MODEL


class ConfigError(RuntimeError):
    """Raised when required settings are missing."""


def _split_csv(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """LLM connection settings.

    ``base_url`` points at any OpenAI-compatible endpoint (for example a LiteLLM
    proxy). When it is empty, requests go to the public OpenAI API.
    """

    api_key: str
    base_url: str | None
    judge_model: str
    combiner_model: str
    target_model: str
    model_choices: list[str] = field(default_factory=list)


def load_settings(env_file: str | None = None) -> Settings:
    """Load settings from the environment, after reading ``env_file`` if it exists.

    Variables:
        OPENAI_API_BASE   OpenAI-compatible endpoint URL (optional).
        LITELLM_API_KEY   Key for that endpoint; falls back to OPENAI_API_KEY.
        OPENAI_API_KEY    Key for api.openai.com when no endpoint is set.
        TARGET_MODEL      Model whose prompt is tuned (optional, default gpt-4o-mini).
        JUDGE_MODEL       Model that scores outputs and rewrites the prompt (optional).
        COMBINER_MODEL    Model that merges per-file reports (optional).
        MODEL_CHOICES     Comma-separated model names offered in the UI (optional).
    """
    load_dotenv(env_file or ".env")

    base_url = os.getenv("OPENAI_API_BASE") or None
    api_key = os.getenv("LITELLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    if not api_key:
        raise ConfigError(
            "No API key found. Set LITELLM_API_KEY (with OPENAI_API_BASE) or "
            "OPENAI_API_KEY. See .env.example."
        )

    judge = os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
    combiner = os.getenv("COMBINER_MODEL") or DEFAULT_COMBINER_MODEL
    target = os.getenv("TARGET_MODEL") or DEFAULT_TARGET_MODEL
    choices = _split_csv(os.getenv("MODEL_CHOICES")) or list(dict.fromkeys([target, judge, combiner]))

    return Settings(
        api_key=api_key,
        base_url=base_url,
        judge_model=judge,
        combiner_model=combiner,
        target_model=target,
        model_choices=choices,
    )
