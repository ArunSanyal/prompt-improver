"""Shared test fixtures: a scripted fake chat model and paths to the sample data."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class FakeLLM:
    """Chat model stand-in: ``respond(prompt)`` decides the reply; every prompt is recorded."""

    def __init__(self, respond: Callable[[str], str]):
        self.respond = respond
        self.prompts: list[str] = []

    def invoke(self, input: str) -> SimpleNamespace:  # noqa: A002
        self.prompts.append(input)
        return SimpleNamespace(content=self.respond(input))


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR
