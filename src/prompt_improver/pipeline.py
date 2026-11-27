"""The prompt-improvement loop: run a prompt, score it, rewrite it, repeat."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import prompts
from .files import pair_with_ground_truth, read_text, write_text
from .llm import ChatModel, ask
from .text_utils import (
    JSONExtractionError,
    extract_json,
    parse_score,
    strip_code_fence,
    truncate,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_EXAMPLE_CHARS = 15_000
DEFAULT_TARGET_SCORE = 95.0
DEFAULT_RETRIES = 2


@dataclass(frozen=True)
class Models:
    """The three model roles.

    target:   the model whose prompt is being tuned (does the extraction).
    judge:    scores each output against its ground truth, and rewrites the prompt.
    combiner: merges the per-file reports into one.
    """

    target: ChatModel
    judge: ChatModel
    combiner: ChatModel


@dataclass
class FileScore:
    """Judge verdict for one output file."""

    score: float
    report: str


@dataclass
class IterationResult:
    """Everything produced by one round (iteration 0 is the starting prompt)."""

    iteration: int
    prompt: str
    score: float
    report: str
    file_scores: dict[str, FileScore] = field(default_factory=dict)
    output_dir: Path | None = None


@dataclass
class RunResult:
    """All rounds of a run plus the best one."""

    iterations: list[IterationResult]
    best: IterationResult
    best_dir: Path


# --------------------------------------------------------------------------- single steps


def run_prompt(prompt: str, input_paths: list[Path], output_dir: Path, llm: ChatModel) -> dict[str, str]:
    """Run ``prompt`` on each input file and save each reply to ``output_dir/<same name>``."""
    outputs: dict[str, str] = {}
    for path in input_paths:
        logger.info("Running prompt on %s", path.name)
        reply = ask(llm, prompts.EXECUTION_TEMPLATE.format(prompt=prompt, input=read_text(path)))
        write_text(output_dir / path.name, reply)
        outputs[path.name] = reply
    return outputs


def _ask_json(llm: ChatModel, prompt: str, retries: int) -> dict:
    """Ask for a JSON reply, retrying when it cannot be parsed."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        reply = ask(llm, prompt)
        try:
            return extract_json(reply)
        except JSONExtractionError as exc:
            last_error = exc
            logger.warning("Reply was not valid JSON (attempt %d of %d).", attempt, retries + 1)
    raise JSONExtractionError(f"No valid JSON after {retries + 1} attempts") from last_error


def score_output(predicted: str, actual: str, judge: ChatModel, retries: int = DEFAULT_RETRIES) -> FileScore:
    """Ask the judge how close ``predicted`` is to ``actual``."""
    prompt = prompts.SIMILARITY_PROMPT.format(predicted_output=predicted, actual_output=actual)
    for attempt in range(1, retries + 2):
        try:
            data = _ask_json(judge, prompt, retries=0)
            return FileScore(
                score=parse_score(data["similarity_score"]),
                report=str(data.get("comparison_report", "")).strip(),
            )
        except (JSONExtractionError, KeyError, ValueError) as exc:
            logger.warning("Judge reply unusable (attempt %d of %d): %s", attempt, retries + 1, exc)
    raise JSONExtractionError(f"Judge gave no usable score after {retries + 1} attempts")


def combine_reports(
    file_scores: dict[str, FileScore], combiner: ChatModel, retries: int = DEFAULT_RETRIES
) -> tuple[float, str]:
    """Return the average score and one merged report.

    The average is computed here, not by the model, so it is exact. If the combiner
    fails to return usable JSON after retries, the per-file reports are joined instead,
    so this never returns an empty result.
    """
    if not file_scores:
        raise ValueError("No file scores to combine.")
    average = round(sum(fs.score for fs in file_scores.values()) / len(file_scores), 2)
    if len(file_scores) == 1:
        return average, next(iter(file_scores.values())).report

    per_file = "\n\n".join(
        f"File {name} (score {fs.score:g}):\n{fs.report}" for name, fs in file_scores.items()
    )
    try:
        data = _ask_json(combiner, prompts.REPORT_COMBINING_PROMPT.format(reports=per_file), retries)
        report = str(data.get("comparison_report", "")).strip()
        if report:
            return average, report
        logger.warning("Combiner returned an empty report; using the per-file reports.")
    except JSONExtractionError:
        logger.warning("Combiner failed; using the per-file reports instead.")
    return average, per_file


def rewrite_prompt(
    current_prompt: str,
    score: float,
    report: str,
    example_input: str,
    example_output: str,
    rewriter: ChatModel,
) -> str:
    """Ask ``rewriter`` for an improved prompt and return it as plain text."""
    reply = ask(
        rewriter,
        prompts.PROMPT_REFINEMENT_PROMPT.format(
            current_prompt=current_prompt,
            comparison_report=report,
            similarity_score=score,
            example_input=example_input,
            example_output=example_output,
        ),
    )
    new_prompt = strip_code_fence(reply)
    if not new_prompt:
        raise ValueError("The rewriter returned an empty prompt.")
    return new_prompt


def choose_example(pairs: list[tuple[Path, Path]], max_chars: int) -> tuple[str, str]:
    """Pick the shortest input (fewest tokens) as the rewriter's example, capped at ``max_chars``."""
    input_path, truth_path = min(pairs, key=lambda pair: pair[0].stat().st_size)
    return truncate(read_text(input_path), max_chars), read_text(truth_path)


# --------------------------------------------------------------------------- full loop


def evaluate_prompt(
    iteration: int,
    prompt: str,
    pairs: list[tuple[Path, Path]],
    run_dir: Path,
    models: Models,
) -> IterationResult:
    """Run ``prompt`` on every paired input, score it, and save the round to disk."""
    round_dir = run_dir / f"iteration_{iteration:02d}"
    outputs = run_prompt(prompt, [inp for inp, _ in pairs], round_dir / "outputs", models.target)

    file_scores = {
        inp.name: score_output(outputs[inp.name], read_text(truth), models.judge) for inp, truth in pairs
    }
    score, report = combine_reports(file_scores, models.combiner)

    result = IterationResult(iteration, prompt, score, report, file_scores, round_dir / "outputs")
    write_text(round_dir / "prompt.txt", prompt)
    write_text(round_dir / "scores.json", json.dumps(_summary(result), indent=2))
    logger.info("Iteration %d: average score %.1f", iteration, score)
    return result


def improve_prompt(
    initial_prompt: str,
    input_dir: Path,
    ground_truth_dir: Path,
    run_dir: Path,
    models: Models,
    max_iterations: int = 3,
    target_score: float = DEFAULT_TARGET_SCORE,
    max_example_chars: int = DEFAULT_MAX_EXAMPLE_CHARS,
    on_iteration: Callable[[IterationResult], None] | None = None,
) -> RunResult:
    """Improve ``initial_prompt`` for up to ``max_iterations`` rounds.

    The starting prompt is scored as iteration 0, so it is returned as best if no
    rewrite beats it. Stops early once a round reaches ``target_score``. Each round is
    saved under ``run_dir/iteration_NN``, and the best round is copied to ``run_dir/best``.
    """
    if not initial_prompt.strip():
        raise ValueError("The starting prompt is empty.")
    if max_iterations < 0:
        raise ValueError("max_iterations must be 0 or more.")

    pairs = pair_with_ground_truth(input_dir, ground_truth_dir)
    example_input, example_output = choose_example(pairs, max_example_chars)

    current = evaluate_prompt(0, initial_prompt.strip(), pairs, run_dir, models)
    history = [current]
    if on_iteration:
        on_iteration(current)

    for iteration in range(1, max_iterations + 1):
        if current.score >= target_score:
            logger.info("Target score %.1f reached; stopping.", target_score)
            break
        new_prompt = rewrite_prompt(
            current.prompt, current.score, current.report, example_input, example_output, models.judge
        )
        current = evaluate_prompt(iteration, new_prompt, pairs, run_dir, models)
        history.append(current)
        if on_iteration:
            on_iteration(current)

    best = max(history, key=lambda r: (r.score, -r.iteration))  # ties go to the earlier round
    best_dir = _save_best(best, history, run_dir)
    return RunResult(history, best, best_dir)


def _summary(result: IterationResult) -> dict:
    return {
        "iteration": result.iteration,
        "score": result.score,
        "report": result.report,
        "files": {name: asdict(fs) for name, fs in result.file_scores.items()},
    }


def _save_best(best: IterationResult, history: list[IterationResult], run_dir: Path) -> Path:
    best_dir = run_dir / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    if best.output_dir is None:
        raise RuntimeError(f"Iteration {best.iteration} has no saved outputs.")
    shutil.copytree(best.output_dir, best_dir / "outputs")
    write_text(best_dir / "prompt.txt", best.prompt)
    summary = {
        "best_iteration": best.iteration,
        "best_score": best.score,
        "scores": {r.iteration: r.score for r in history},
    }
    write_text(run_dir / "summary.json", json.dumps(summary, indent=2))
    return best_dir
