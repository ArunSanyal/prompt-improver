from types import SimpleNamespace

from prompt_improver.llm import ask, describe_error


class FakeStatusError(Exception):
    status_code = 404


def test_describe_error_hides_html_pages():
    text = describe_error(FakeStatusError("<html><body><h1>Error: Page not found</h1></body></html>"))
    assert text == "FakeStatusError: HTTP 404: the server returned an HTML error page"


def test_describe_error_is_one_short_line():
    text = describe_error(ValueError("line one\nline two " + "x" * 500))
    assert "\n" not in text and len(text) < 230


def test_ask_joins_content_blocks():
    llm = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=[{"text": "a"}, {"text": "b"}]))
    assert ask(llm, "hi") == "ab"
