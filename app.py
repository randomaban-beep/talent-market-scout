"""Minimal web UI that handles the pause/resume. Run: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from talent_scout.cli import pending_interrupt
from talent_scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", layout="wide")
st.title("Talent Market Scout")


@st.cache_resource
def get_graph():
    return build_graph()      # one MemorySaver shared across reruns of this process


graph = get_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
cfg = {"configurable": {"thread_id": st.session_state.thread_id}}

if st.session_state.thread_id is None:
    with st.form("request"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        c1, c2, c3 = st.columns(3)
        seniority = c1.text_input("Seniority (optional)")
        work_mode = c2.selectbox("Work mode", ["", "remote", "hybrid", "on-site"])
        currency = c3.text_input("Currency (optional)", placeholder="INR")
        approve = st.checkbox("Let me approve the search plan before fetching")
        go = st.form_submit_button("Run")
    if go and role and location:
        st.session_state.thread_id = uuid.uuid4().hex
        cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Working..."):
            graph.invoke({"request": {"role": role, "location": location, "seniority": seniority or None,
                                      "work_mode": work_mode or None, "currency": currency or None},
                          "approve_plan": approve}, cfg)
        st.rerun()
else:
    payload = pending_interrupt(graph, cfg)
    if payload and payload["type"] == "clarify":
        with st.form("clarify"):
            st.subheader("A few quick questions")
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(payload["questions"])]
            if st.form_submit_button("Continue"):
                with st.spinner("Resuming..."):
                    graph.invoke(Command(resume=answers), cfg)
                st.rerun()
    elif payload and payload["type"] == "approve_plan":
        with st.form("plan"):
            st.subheader("Review the search plan")
            edited = st.text_area("Plan (JSON, edit if needed)", json.dumps(payload["plan"], indent=2), height=300)
            if st.form_submit_button("Approve and fetch"):
                try:
                    resume = json.loads(edited)
                except json.JSONDecodeError:
                    resume = {}
                with st.spinner("Fetching and analysing..."):
                    graph.invoke(Command(resume=resume), cfg)
                st.rerun()
    else:
        values = graph.get_state(cfg).values
        if values.get("brief_markdown"):
            st.markdown(values["brief_markdown"])
            st.download_button("Download JSON", json.dumps(values["brief"], indent=2), "brief.json")
        else:
            st.info("No result yet.")
    if st.button("Start over"):
        st.session_state.thread_id = None
        st.rerun()
