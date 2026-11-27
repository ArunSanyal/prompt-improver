"""Streamlit UI for the prompt improver.

Run from the project root:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAIError

from prompt_improver.config import ConfigError, Settings, load_settings
from prompt_improver.files import list_text_files, read_text, write_text
from prompt_improver.llm import build_llm, describe_error
from prompt_improver.pipeline import IterationResult, Models, improve_prompt, run_prompt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "sample_data"
WORKSPACE = PROJECT_ROOT / "workspace"
INPUT_DIR = WORKSPACE / "inputs"
GROUND_TRUTH_DIR = WORKSPACE / "ground_truth"
RUNS_DIR = WORKSPACE / "runs"


@st.cache_resource
def get_settings() -> Settings:
    return load_settings(str(PROJECT_ROOT / ".env"))


def safe_name(name: str) -> str:
    """Keep only the file name, so uploads cannot write outside the workspace."""
    return Path(name).name


def load_sample_data() -> None:
    for sub, target in (("inputs", INPUT_DIR), ("ground_truth", GROUND_TRUTH_DIR)):
        target.mkdir(parents=True, exist_ok=True)
        for path in (SAMPLE_DIR / sub).glob("*.txt"):
            shutil.copy2(path, target / path.name)


def iteration_table(results: list[IterationResult]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "iteration": [r.iteration for r in results],
            "score": [r.score for r in results],
            **{
                name: [r.file_scores[name].score if name in r.file_scores else None for r in results]
                for name in (results[0].file_scores if results else {})
            },
        }
    ).set_index("iteration")


st.set_page_config(page_title="Prompt Improver", layout="wide")
st.title("Prompt Improver")

try:
    settings = get_settings()
except ConfigError as exc:
    st.error(f"Configuration problem: {exc}")
    st.stop()

left, right = st.columns([1, 1.5])

with left:
    st.subheader("1. Documents")
    if st.button("Load sample data", use_container_width=True):
        load_sample_data()
        st.success("Copied sample_data/ into the workspace.")

    uploaded = st.file_uploader("Upload input documents (.txt)", type=["txt"], accept_multiple_files=True)
    for file in uploaded or []:
        write_text(INPUT_DIR / safe_name(file.name), file.getvalue().decode("utf-8", errors="replace"))

    inputs = list_text_files(INPUT_DIR) if INPUT_DIR.is_dir() else []
    st.caption(f"{len(inputs)} input file(s) in workspace/inputs")

    st.subheader("2. Ground truth")
    if inputs:
        chosen = st.selectbox("Document", [p.name for p in inputs])
        truth_path = GROUND_TRUTH_DIR / chosen
        truth = st.text_area(
            "Correct output for this document",
            value=read_text(truth_path) if truth_path.is_file() else "",
            height=200,
            key=f"truth-{chosen}",
        )
        if st.button("Save ground truth", use_container_width=True):
            write_text(truth_path, truth)
            st.success(f"Saved ground truth for {chosen}.")
    else:
        st.info("Upload a document or load the sample data first.")

with right:
    st.subheader("3. Prompt")
    default_prompt = read_text(SAMPLE_DIR / "initial_prompt.txt")
    prompt_text = st.text_area("Starting prompt", value=default_prompt, height=220)

    model_name = st.selectbox("Model to tune the prompt for", [*settings.model_choices, "Other"])
    if model_name == "Other":
        model_name = st.text_input("Model name").strip()
    iterations = st.number_input("Iterations", min_value=0, max_value=10, value=2, step=1)

    improve_col, run_col = st.columns(2)
    improve_clicked = improve_col.button("Improve prompt", type="primary", use_container_width=True)
    run_clicked = run_col.button("Run prompt once", use_container_width=True)

    if (improve_clicked or run_clicked) and not (model_name and prompt_text.strip() and inputs):
        st.error("Choose a model, write a prompt and add at least one input first.")
    elif improve_clicked or run_clicked:
        run_dir = RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        target = build_llm(settings, model_name)
        try:
            if run_clicked:
                with st.spinner("Running prompt..."):
                    st.session_state["run_outputs"] = run_prompt(prompt_text, inputs, run_dir, target)
                st.session_state.pop("result", None)
            else:
                models = Models(
                    target=target,
                    judge=build_llm(settings, settings.judge_model),
                    combiner=build_llm(settings, settings.combiner_model),
                )
                progress = st.empty()
                done: list[IterationResult] = []

                def show_progress(result: IterationResult) -> None:
                    done.append(result)
                    progress.dataframe(iteration_table(done))

                with st.spinner("Improving prompt (each round runs, scores and rewrites)..."):
                    st.session_state["result"] = improve_prompt(
                        prompt_text, INPUT_DIR, GROUND_TRUTH_DIR, run_dir, models,
                        max_iterations=int(iterations), on_iteration=show_progress,
                    )
                progress.empty()
                st.session_state.pop("run_outputs", None)
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
        except OpenAIError as exc:
            st.error(f"LLM request failed: {describe_error(exc)}")

    result = st.session_state.get("result")
    if result:
        st.subheader("Scores per iteration")
        table = iteration_table(result.iterations)
        st.line_chart(table["score"])
        st.dataframe(table)
        best = result.best
        st.success(f"Best: iteration {best.iteration}, score {best.score:.1f}. Saved to {result.best_dir}")
        st.text_area("Best prompt", result.best.prompt, height=250)
        with st.expander("Combined report for the best iteration"):
            st.write(result.best.report)
        for r in result.iterations:
            with st.expander(f"Iteration {r.iteration} (score {r.score:.1f}): prompt and outputs"):
                st.code(r.prompt, language=None)
                if r.output_dir:
                    for path in list_text_files(r.output_dir):
                        st.markdown(f"**{path.name}** (score {r.file_scores[path.name].score:g})")
                        st.code(read_text(path), language=None)

    outputs = st.session_state.get("run_outputs")
    if outputs:
        st.subheader("Outputs")
        for name, text in outputs.items():
            st.markdown(f"**{name}**")
            st.code(text, language=None)
