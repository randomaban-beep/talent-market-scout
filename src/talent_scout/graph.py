"""Graph wiring. See README for the diagram."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "assess_clarity", "clarify", "apply_answers", "plan_search", "approve_plan",
                 "fetch_postings", "broaden", "analyse_batch", "aggregate", "write_brief"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    # decision 1: clear -> plan, ambiguous -> pause and ask
    g.add_conditional_edges("assess_clarity", nodes.route_clarity, ["clarify", "plan_search"])
    g.add_edge("clarify", "apply_answers")
    g.add_edge("apply_answers", "assess_clarity")       # re-check after answers (bounded by MAX_CLARIFY_ROUNDS)
    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["approve_plan", "fetch_postings"])
    g.add_edge("approve_plan", "fetch_postings")
    # decision 2: enough postings -> parallel analysis, else broaden and fetch again (max 2 retries)
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch, ["broaden", "analyse_batch", "aggregate"])
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
