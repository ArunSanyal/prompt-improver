"""Pipeline tests on the synthetic sample data, with fake models instead of API calls."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from conftest import FakeLLM
from prompt_improver.files import pair_with_ground_truth, read_text
from prompt_improver.pipeline import (
    FileScore,
    Models,
    combine_reports,
    improve_prompt,
    score_output,
)

GOOD_MARK = "IMPROVED"


def make_models(sample_dir, judge_scores=None, rewrite_to=f"{GOOD_MARK} prompt"):
    """Target returns the ground truth only when the prompt contains GOOD_MARK."""
    truths = {p.stem: read_text(p) for p in (sample_dir / "ground_truth").glob("*.txt")}

    def target(prompt: str) -> str:
        if prompt.startswith(GOOD_MARK):
            deal = next(stem for stem in truths if f"File Name: {stem}" in prompt)
            return truths[deal]
        return "Closing Dates: unknown"

    def judge(prompt: str) -> str:
        if prompt.startswith("You are an expert in prompt engineering"):
            return f"```\n{rewrite_to}\n```"
        predicted = prompt.split("PREDICTED OUTPUT:\n")[1].split("\n\nACTUAL OUTPUT:")[0]
        score = 100 if predicted.strip() in [t.strip() for t in truths.values()] else 20
        return f'```json\n{{"similarity_score": "{score}", "comparison_report": "score {score}"}}\n```'

    def combiner(prompt: str) -> str:
        return '{"comparison_report": "Values are missing in every file."}'

    return Models(FakeLLM(target), FakeLLM(judge), FakeLLM(combiner))


@pytest.fixture
def run_dir(tmp_path):
    return tmp_path / "run"


def test_sample_inputs_pair_with_ground_truth(sample_dir):
    pairs = pair_with_ground_truth(sample_dir / "inputs", sample_dir / "ground_truth")
    assert [p[0].name for p in pairs] == ["example_robotics.txt", "sample_biotech.txt"]


def test_sample_data_matches_the_generator(sample_dir, monkeypatch):
    """The committed samples are exactly what tools/make_sample_data.py produces."""
    script = Path(__file__).resolve().parent.parent / "tools" / "make_sample_data.py"
    spec = importlib.util.spec_from_file_location("make_sample_data", script)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "make_sample_data", module)  # needed by @dataclass
    spec.loader.exec_module(module)
    for build in (module.example_robotics, module.sample_biotech):
        text, truth = build()
        name = f"{build.__name__}.txt"
        assert read_text(sample_dir / "inputs" / name) == text + "\n"
        expected = "\n".join(f"{k}: {v}" for k, v in truth.items()) + "\n"
        assert read_text(sample_dir / "ground_truth" / name) == expected
        # Every expected value appears in the document (amounts and dates in document style).
        assert truth["Anti-Dilution Type"].lower() in text.lower()


def test_improvement_loop_on_sample_data(sample_dir, run_dir):
    models = make_models(sample_dir)
    result = improve_prompt(
        read_text(sample_dir / "initial_prompt.txt"),
        sample_dir / "inputs",
        sample_dir / "ground_truth",
        run_dir,
        models,
        max_iterations=3,
    )

    # Iteration 0 is the starting prompt; iteration 1 reaches 100 and stops the loop early.
    assert [r.iteration for r in result.iterations] == [0, 1]
    assert [r.score for r in result.iterations] == [20.0, 100.0]
    assert result.best.iteration == 1
    # The rewriter's code fence is stripped and the prompt is a plain string.
    assert result.best.prompt == f"{GOOD_MARK} prompt"
    # The new prompt string (not a message object) is what the target model received.
    assert all(p.startswith(GOOD_MARK) for p in models.target.prompts[2:])

    # Every round's outputs are saved, and the best round is copied to best/.
    for i in (0, 1):
        assert sorted(p.name for p in (run_dir / f"iteration_{i:02d}" / "outputs").iterdir()) == [
            "example_robotics.txt",
            "sample_biotech.txt",
        ]
    assert read_text(run_dir / "best" / "outputs" / "sample_biotech.txt") == read_text(
        sample_dir / "ground_truth" / "sample_biotech.txt"
    )
    summary = json.loads(read_text(run_dir / "summary.json"))
    assert summary["best_iteration"] == 1


def test_starting_prompt_is_returned_when_rewrites_are_worse(sample_dir, run_dir):
    models = make_models(sample_dir, rewrite_to="a worse prompt")
    result = improve_prompt(
        "Extract the fields.", sample_dir / "inputs", sample_dir / "ground_truth", run_dir, models, max_iterations=2
    )
    assert len(result.iterations) == 3
    assert result.best.iteration == 0
    assert result.best.prompt == "Extract the fields."


def test_example_document_sent_to_rewriter_is_capped(sample_dir, run_dir):
    models = make_models(sample_dir)
    improve_prompt(
        "Extract.", sample_dir / "inputs", sample_dir / "ground_truth", run_dir, models,
        max_iterations=1, max_example_chars=500,
    )
    rewrite_prompts = [p for p in models.judge.prompts if p.startswith("You are an expert in prompt engineering")]
    assert len(rewrite_prompts) == 1
    example = rewrite_prompts[0].split("EXAMPLE INPUT:\n")[1].split("\n\nEXAMPLE GROUND-TRUTH OUTPUT:")[0]
    assert "[... truncated" in example
    assert len(example) < 600


def test_combine_reports_falls_back_when_combiner_never_returns_json():
    combiner = FakeLLM(lambda _: "Sorry, here is prose instead of JSON.")
    scores = {"a.txt": FileScore(40, "missing dates"), "b.txt": FileScore(60, "wrong totals")}

    average, report = combine_reports(scores, combiner, retries=2)

    assert average == 50.0
    assert "missing dates" in report and "wrong totals" in report
    assert len(combiner.prompts) == 3  # first try + 2 retries


def test_combine_reports_uses_combiner_text_but_computes_average_itself():
    combiner = FakeLLM(lambda _: '{"similarity_score": 99, "comparison_report": "dates are wrong"}')
    scores = {"a.txt": FileScore(40, "x"), "b.txt": FileScore(70, "y")}
    assert combine_reports(scores, combiner) == (55.0, "dates are wrong")


def test_score_output_retries_then_succeeds():
    replies = iter(["no json here", '{"similarity_score": "75%", "comparison_report": "close"}'])
    judge = FakeLLM(lambda _: next(replies))
    assert score_output("a", "b", judge) == FileScore(75.0, "close")


def test_missing_ground_truth_is_a_clear_error(sample_dir, tmp_path):
    inputs = tmp_path / "inputs"
    shutil.copytree(sample_dir / "inputs", inputs)
    (tmp_path / "truth").mkdir()
    with pytest.raises(ValueError, match="ground-truth"):
        pair_with_ground_truth(inputs, tmp_path / "truth")


def test_empty_input_folder_says_no_input_files(sample_dir, tmp_path):
    (tmp_path / "inputs").mkdir()
    with pytest.raises(ValueError, match="No input files"):
        pair_with_ground_truth(tmp_path / "inputs", sample_dir / "ground_truth")
