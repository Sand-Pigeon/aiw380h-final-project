import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import backend_interface

st.set_page_config(page_title="Benchmark Mode", page_icon="\U0001F4CA")
st.title("Benchmark Mode")
st.caption("Accuracy on CounselingBench: retrieval-augmented pipeline vs. no-retrieval baseline.")

runs = backend_interface.list_benchmark_runs()

if not runs:
    st.info(
        "No benchmark results yet. Run `benchmark_mode.py` to generate a results file "
        "under `reports/`."
    )
else:
    selected_run = runs[0] if len(runs) == 1 else st.selectbox("Backend / run", runs)
    results = backend_interface.load_benchmark_results(selected_run)

    if results is None:
        st.info(
            "No benchmark results yet. Run `benchmark_mode.py` to generate a results file "
            "under `reports/`."
        )
    else:
        st.caption(f"{results.n_questions} questions evaluated")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Baseline accuracy (no retrieval)", f"{results.overall['baseline']:.0%}")
        with col2:
            st.metric("RAG accuracy", f"{results.overall['rag']:.0%}")

        st.subheader("Accuracy by competency")
        competency_df = pd.DataFrame(results.by_competency).T.rename(
            columns={"baseline": "Baseline", "rag": "RAG"}
        )
        st.bar_chart(competency_df)
