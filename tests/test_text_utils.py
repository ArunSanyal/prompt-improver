import pytest

from prompt_improver.text_utils import (
    JSONExtractionError,
    extract_json,
    parse_score,
    strip_code_fence,
    truncate,
)


@pytest.mark.parametrize(
    "reply",
    [
        '{"similarity_score": 80, "comparison_report": "ok"}',
        '```json\n{"similarity_score": 80, "comparison_report": "ok"}\n```',
        '```\n{"similarity_score": 80, "comparison_report": "ok"}\n```',
        'Here is the result:\n{"similarity_score": 80, "comparison_report": "ok"}\nThanks.',
    ],
)
def test_extract_json_with_or_without_fence(reply):
    assert extract_json(reply) == {"similarity_score": 80, "comparison_report": "ok"}


def test_extract_json_raises_when_there_is_no_json():
    with pytest.raises(JSONExtractionError):
        extract_json("I could not compare these files.")


@pytest.mark.parametrize("value,expected", [(87, 87.0), ("87", 87.0), ("87%", 87.0), ("87/100", 87.0), (140, 100.0)])
def test_parse_score(value, expected):
    assert parse_score(value) == expected


def test_parse_score_rejects_text():
    with pytest.raises(ValueError):
        parse_score("high")


def test_strip_code_fence_only_strips_a_wrapping_fence():
    assert strip_code_fence("```text\nExtract the fields.\n```") == "Extract the fields."
    assert strip_code_fence("Use ``` for code.") == "Use ``` for code."


def test_truncate_marks_the_cut():
    assert truncate("short", 10) == "short"
    cut = truncate("x" * 50, 10)
    assert cut.startswith("x" * 10) and "40 more characters" in cut
