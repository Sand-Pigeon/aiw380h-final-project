import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

import backend_interface

st.set_page_config(page_title="Counsel Mode", page_icon="\U0001F4AC")

with st.sidebar:
    st.markdown(
        "**This is a support tool, not a replacement for a licensed counselor "
        "or a crisis line.**"
    )
    st.markdown(
        "**If you are in crisis:**\n"
        "- Call or text **988** (Suicide & Crisis Lifeline)\n"
        "- Text **HOME** to **741741** (Crisis Text Line)"
    )
    backend = st.selectbox("Response backend", backend_interface.list_available_backends())

st.title("Counsel Mode")

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render_message(role: str, content: str, is_escalation: bool) -> None:
    with st.chat_message(role):
        if is_escalation:
            st.warning(content)
        else:
            st.markdown(content)


for msg in st.session_state.messages:
    _render_message(msg["role"], msg["content"], msg.get("is_escalation", False))

prompt = st.chat_input("What's on your mind?")
if prompt and prompt.strip():
    prompt = prompt.strip()
    st.session_state.messages.append({"role": "user", "content": prompt, "is_escalation": False})
    _render_message("user", prompt, False)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    response = backend_interface.get_counsel_response(prompt, history, backend)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.text,
            "is_escalation": response.is_escalation,
        }
    )
    _render_message("assistant", response.text, response.is_escalation)
