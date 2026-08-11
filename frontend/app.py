import streamlit as st

st.set_page_config(page_title="CounselorBot", page_icon="\U0001F4AC")

st.title("CounselorBot")
st.write(
    "A retrieval-grounded conversational support tool, plus a benchmark dashboard "
    "for evaluating the underlying RAG pipeline against CounselingBench."
)
st.write("Use the sidebar to open **Counsel Mode** (chat) or **Benchmark Mode** (results).")
st.warning(
    "This is a support tool, not a replacement for a licensed counselor or a crisis line. "
    "If you are in crisis, call or text **988** (Suicide & Crisis Lifeline) or text "
    "**HOME** to **741741** (Crisis Text Line)."
)
