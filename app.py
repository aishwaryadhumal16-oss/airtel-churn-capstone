"""E4: the care console. Run with:  streamlit run app.py   (offline: no key, no network)."""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store

st.title("Airtel Care Desk")


@st.cache_resource
def load_store():
    """Build the chunk store once, using the configuration selected in Part E2."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    return choice, build_store(choice["strategy"])


choice, store = load_store()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = answer(question, store, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.title("History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
