from __future__ import annotations

import pandas as pd
import streamlit as st
from openai import OpenAIError

from src.agent import CONDITIONS, run_experiment
from src.models import ExperimentResult
from src.openrouter import MODEL, ask_openrouter, openrouter_configured

st.set_page_config(page_title="Self-Reflective Agent", page_icon="🪞", layout="wide")


def _telemetry_frame(result: ExperimentResult) -> pd.DataFrame:
    rows = [
        {
            "condition": row.condition,
            "iteration": row.iteration,
            "pass rate": row.score,
            "constraint violations": row.constraint_violations,
            "answer changes": row.answer_changes,
            "answer-flip rate": row.answer_flip_rate,
            "tokens": row.tokens,
            "latency (ms)": row.latency_ms,
            "cost ($)": row.cost_usd,
        }
        for row in result.telemetry
    ]
    return pd.DataFrame(rows)


st.title("🪞 Self-Reflective Agent")
st.caption("Solve → judge against a rubric → convert critique into constraints → regenerate → measure.")

with st.sidebar:
    st.header("Experiment setup")
    mode_label = st.selectbox(
        "Test run",
        ["Word problems (GSM8K-style)", "Stale factual questions"],
        key="test_mode",
    )
    mode = "word" if mode_label.startswith("Word") else "facts"
    full_size = 100 if mode == "word" else 50
    limit = st.number_input("Examples", min_value=1, max_value=full_size, value=full_size, step=1)
    iterations = st.slider("Generations", min_value=1, max_value=5, value=3)
    st.caption(f"Model: `{MODEL}`")
    if openrouter_configured():
        st.success("OpenRouter backend ready")
    else:
        st.warning("Set OPENROUTER_API_KEY before starting an evaluation.")

if st.button("Start evaluation", key="start_run", type="primary"):
    if not openrouter_configured():
        st.error("OPENROUTER_API_KEY is required. Add it to the host environment and restart the app.")
    else:
        try:
            st.session_state.live_probe = ask_openrouter("Reply with the single word READY.")
        except (OpenAIError, RuntimeError) as exc:
            st.error(f"OpenRouter request failed: {exc}")
        else:
            with st.spinner("Running solve, critique, and regeneration loop…"):
                st.session_state.result = run_experiment(mode, int(limit), iterations)

result = st.session_state.get("result")
if result is None:
    st.info("Choose a test run and start an evaluation to see live telemetry and the comparison dashboard.")
else:
    assert isinstance(result, ExperimentResult)
    if st.session_state.get("live_probe"):
        st.info(f"OpenRouter `{MODEL}` connection verified: `{st.session_state.live_probe.strip()}`")
    st.success(f"Completed {len(result.examples)} {mode_label.lower()} with {iterations} generations.")
    telemetry = _telemetry_frame(result)
    latest = telemetry.sort_values("iteration").groupby("condition", as_index=False).tail(1)
    cols = st.columns(4)
    cols[0].metric("Best pass rate", f"{latest['pass rate'].max():.1%}")
    cols[1].metric("Answer-flip rate", f"{telemetry['answer-flip rate'].mean():.1%}")
    cols[2].metric("Constraint violations", f"{int(telemetry['constraint violations'].sum())}")
    cols[3].metric("Cost", f"${telemetry['cost ($)'].sum():.5f}")

    st.subheader("Pass rate across generations")
    chart_data = telemetry.pivot(index="iteration", columns="condition", values="pass rate").reindex(columns=CONDITIONS)
    st.line_chart(chart_data, y_label="Pass rate", x_label="Generation")
    st.caption("The headline comparison: no-loop vs. critique-only vs. constraint-injected.")

    st.subheader("Baseline comparison")
    st.bar_chart(latest.set_index("condition")["pass rate"], y_label="Final pass rate")

    if mode == "facts":
        st.subheader("Stale-factual error breakdown")
        st.metric("Web lookups completed", result.lookup_count)
        breakdown = pd.DataFrame(result.error_breakdown).T
        st.bar_chart(breakdown, y_label="Examples")
        st.caption("Categories remain separate so lookup failures are not hidden as reasoning failures.")

    st.subheader("Per-iteration telemetry")
    st.dataframe(telemetry, width="stretch", hide_index=True)

    with st.expander("Walkthrough: which constraint repaired the wrong step", expanded=True):
        walkthrough = result.walkthrough
        st.markdown(f"**Problem:** {walkthrough.prompt}")
        st.markdown(f"**Initial answer:** `{walkthrough.initial_answer}`")
        st.markdown(f"**Judge critique:** {walkthrough.critique}")
        st.markdown(f"**Checkable constraint:** {walkthrough.constraint_text}")
        st.markdown(f"**Repaired step:** {walkthrough.repaired_step}")
        st.markdown(f"**Final answer:** `{walkthrough.final_answer}` (ground truth: `{walkthrough.ground_truth}`)")

    calibration = result.calibration
    st.subheader("Judge calibration against ground truth")
    st.write(
        f"Sample count: **{calibration.sample_count}** · Correct judgments: **{calibration.correct}** · "
        f"False positives: **{calibration.false_positive}** · False negatives: **{calibration.false_negative}**"
    )
