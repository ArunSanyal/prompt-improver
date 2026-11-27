"""Command-line entry point.

Examples:
    python -m prompt_improver improve --prompt-file sample_data/initial_prompt.txt
    python -m prompt_improver run --prompt-file sample_data/initial_prompt.txt
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from openai import OpenAIError

from .config import ConfigError, load_settings
from .files import list_text_files, read_text
from .llm import build_llm, describe_error
from .pipeline import (
    DEFAULT_MAX_EXAMPLE_CHARS,
    DEFAULT_TARGET_SCORE,
    Models,
    improve_prompt,
    run_prompt,
)

logger = logging.getLogger("prompt_improver")


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prompt-file", type=Path, required=True, help="Text file holding the starting prompt")
    common.add_argument("--input-dir", type=Path, default=Path("sample_data/inputs"))
    common.add_argument("--output-dir", type=Path, default=Path("runs"), help="Where results are written")
    common.add_argument("--model", help="Model to tune the prompt for (default: TARGET_MODEL)")
    common.add_argument("--env-file", default=".env", help="Path to a .env file (default: .env)")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(prog="prompt_improver", description="Improve an extraction prompt.")
    sub = parser.add_subparsers(dest="command", required=True)

    improve = sub.add_parser("improve", parents=[common], help="Iteratively improve the prompt against ground truth")
    improve.add_argument("--ground-truth-dir", type=Path, default=Path("sample_data/ground_truth"))
    improve.add_argument("--iterations", type=int, default=3)
    improve.add_argument("--target-score", type=float, default=DEFAULT_TARGET_SCORE)
    improve.add_argument("--max-example-chars", type=int, default=DEFAULT_MAX_EXAMPLE_CHARS)

    sub.add_parser("run", parents=[common], help="Run the prompt once on every input, without scoring")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the chosen command, and return an exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Third-party HTTP logs can include request details; keep them quiet.
    for noisy in ("httpx", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        settings = load_settings(args.env_file)
        prompt = read_text(args.prompt_file)
        target = build_llm(settings, args.model or settings.target_model)
        run_dir = args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")

        if args.command == "run":
            inputs = list_text_files(args.input_dir)
            if not inputs:
                raise ValueError(f"No input files (.txt) found in {args.input_dir}.")
            run_prompt(prompt, inputs, run_dir, target)
            print(f"Outputs written to {run_dir}")
            return 0

        models = Models(
            target=target,
            judge=build_llm(settings, settings.judge_model),
            combiner=build_llm(settings, settings.combiner_model),
        )
        result = improve_prompt(
            prompt,
            args.input_dir,
            args.ground_truth_dir,
            run_dir,
            models,
            max_iterations=args.iterations,
            target_score=args.target_score,
            max_example_chars=args.max_example_chars,
        )
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    except OpenAIError as exc:
        logger.error("LLM request failed: %s", describe_error(exc))
        return 1

    print("\nScores per iteration:")
    for r in result.iterations:
        marker = "  <- best" if r is result.best else ""
        print(f"  iteration {r.iteration}: {r.score:.1f}{marker}")
    print(f"\nBest prompt and outputs: {result.best_dir}\n")
    print(result.best.prompt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
