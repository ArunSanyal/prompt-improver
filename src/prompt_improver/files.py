"""File helpers: finding inputs, pairing them with ground truth, reading and writing text."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def list_text_files(directory: Path) -> list[Path]:
    """Return the ``.txt`` files in ``directory``, sorted by name."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".txt")


def pair_with_ground_truth(input_dir: Path, ground_truth_dir: Path) -> list[tuple[Path, Path]]:
    """Pair each input file with the ground-truth file of the same name.

    Inputs without ground truth are skipped with a warning. Raises ``ValueError`` when
    the input folder has no ``.txt`` files, or when nothing can be paired, because
    nothing could be scored.
    """
    inputs = list_text_files(input_dir)
    if not inputs:
        raise ValueError(f"No input files (.txt) found in {input_dir}.")
    pairs: list[tuple[Path, Path]] = []
    for input_path in inputs:
        truth_path = ground_truth_dir / input_path.name
        if truth_path.is_file():
            pairs.append((input_path, truth_path))
        else:
            logger.warning("No ground truth for %s; it will not be scored.", input_path.name)
    if not pairs:
        raise ValueError(
            f"No input in {input_dir} has a ground-truth file with the same name in {ground_truth_dir}."
        )
    return pairs


def read_text(path: Path) -> str:
    """Read a UTF-8 text file (undecodable bytes are replaced, never dropped silently)."""
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text, creating parent folders as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
