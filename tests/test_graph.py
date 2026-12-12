"""End-to-end graph tests with a fake LLM and a fake jobs API (no keys, no network)."""
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from talent_scout import config, llm, nodes, tools
from talent_scout.graph import build_graph
from talent_scout.models import (BatchExtraction, BriefNarrative, ClarityCheck, PostingExtraction,
                                 RefinedRequest, SearchPlan)


# ------------------------------------------------------------------------- fakes
class FakeLLM:
    """Dispatches on schema class. `ambiguous_first` makes the first clarity check ask a question."""

    def __init__(self, ambiguous_first=False, fail_narrative=False):
        self.ambiguous_first = ambiguous_first
        self.fail_narrative = fail_narrative
        self.clarity_calls = 0
        self.refine_calls = 0

    def __call__(self, schema, system, user):
        if schema is ClarityCheck:
            self.clarity_calls += 1
            if self.ambiguous_first and self.clarity_calls == 1:
                return ClarityCheck(is_clear=False, questions=["Which engineering field?"],
                                    assumptions=["Software engineering"], reasoning="ambiguous")
            return ClarityCheck(is_clear=True, questions=[], assumptions=["Whole city"], reasoning="ok")
        if schema is RefinedRequest:
            self.refine_calls += 1
            return RefinedRequest(role="Software Engineer", location="Texas", seniority=None,
                                  work_mode=None, currency=None, notes=None)
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Software Engineer"], where="Texas", country="us",
                              max_days_old=30, distance_km=10, target_postings=60, currency="USD",
                              rationale="test")
        if schema is BatchExtraction:
            ids = [line.split('"id": "')[1].split('"')[0] for line in user.splitlines() if '"id": "' in line]
            return BatchExtraction(items=[PostingExtraction(
                id=i, is_relevant=True, skills=["Python", "Postgres"], seniority="mid", work_mode="hybrid")
                for i in ids])
        if schema is BriefNarrative:
            if self.fail_narrative:
                raise llm.StructuredOutputError("boom")
            return BriefNarrative(summary="A busy market.", suggested_title="Software Engineer",
                                  outlook_rating="Competitive", outlook_reason="Many employers, shared skills.")
        raise AssertionError(schema)


class FakeToolModel:
    """Stands in for ChatOpenAI.bind_tools: calls search_jobs once, then says DONE."""

    def __init__(self, make_calls=True):
        self.make_calls = make_calls
        self.turn = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        self.turn += 1
        if self.turn == 1 and self.make_calls:
            return AIMessage(content="", tool_calls=[{
                "name": "search_jobs", "id": "c1", "type": "tool_call",
                "args": {"what": "Software Engineer", "where": "Texas", "country": "us", "pages": 1}}])
        return AIMessage(content="DONE")


def make_http(per_attempt_counts):
    """Fake Adzuna: returns the next count of results on each call."""
    calls = {"n": 0}

    def fake(url, params):
        i = min(calls["n"], len(per_attempt_counts) - 1)
        calls["n"] += 1
        base = calls["n"] * 1000
        n = per_attempt_counts[i]
        if n is None:
            raise tools.AdzunaError("HTTP 429")
        return {"count": n, "results": [{
            "id": base + k, "title": f"Software Engineer {base + k}", "created": "2026-12-05T00:00:00Z",
            "company": {"display_name": f"Company {k % 12}"}, "location": {"display_name": "Austin, Texas"},
            "description": "Build services in Python and Postgres.",
            "salary_min": 100_000 + k * 1000, "salary_max": 120_000 + k * 1000, "salary_is_predicted": "0"}
            for k in range(n)]}
    return fake, calls


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setattr(config, "MIN_POSTINGS", 30)
    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: FakeToolModel())


def install(monkeypatch, fake_llm, counts):
    monkeypatch.setattr(llm, "structured", fake_llm)
    http, calls = make_http(counts)
    monkeypatch.setattr(tools, "_http_get", http)
    return calls


REQ = {"request": {"role": "Software Engineer", "location": "Texas"}}


# ------------------------------------------------------------------------- tests
def test_clear_request_skips_pause_and_produces_brief(monkeypatch):
    install(monkeypatch, FakeLLM(), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}
    g.invoke(REQ, cfg)
    snap = g.get_state(cfg)
    assert not snap.next and not any(t.interrupts for t in snap.tasks)
    b = snap.values["brief"]
    assert b["run_notes"]["questions_and_answers"] == []
    assert b["run_notes"]["postings_relevant"] == 50
    assert b["hiring_outlook"]["rating"] == "Competitive"
    assert b["recommendations"]["top_skills"][:2] == ["PostgreSQL", "Python"]      # "Postgres" merged; ties sorted by name
    assert b["recommendations"]["salary_band"]["postings_with_salary"] == 50
    assert "## Hiring outlook" in snap.values["brief_markdown"]


def test_ambiguous_request_pauses_then_resumes_on_same_thread(monkeypatch):
    fake = FakeLLM(ambiguous_first=True)
    install(monkeypatch, fake, [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t2"}}
    g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg)

    snap = g.get_state(cfg)
    assert snap.next == ("clarify",)                                   # paused at the right node
    payload = snap.tasks[0].interrupts[0].value
    assert payload["questions"] == ["Which engineering field?"]
    assert "brief" not in snap.values                                  # nothing finished yet

    g.invoke(Command(resume=["Software"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next
    assert snap.values["request"]["role"] == "Software Engineer"       # answers merged into state
    assert snap.values["brief"]["run_notes"]["questions_and_answers"] == [
        {"question": "Which engineering field?", "answer": "Software"}]
    assert fake.clarity_calls == 2 and fake.refine_calls == 1          # re-checked after the answer


def test_optional_detail_questions_are_dropped(monkeypatch):
    class Chatty(FakeLLM):
        def __call__(self, schema, system, user):
            if schema is ClarityCheck:
                return ClarityCheck(is_clear=False, assumptions=[], reasoning="x", questions=[
                    "Which engineering field?", "Is this position remote or on-site?",
                    "What seniority level are you considering?"])
            return super().__call__(schema, system, user)

    install(monkeypatch, Chatty(), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t11"}}
    g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg)
    assert g.get_state(cfg).tasks[0].interrupts[0].value["questions"] == ["Which engineering field?"]


def test_only_optional_questions_means_no_pause(monkeypatch):
    class OnlyOptional(FakeLLM):
        def __call__(self, schema, system, user):
            if schema is ClarityCheck:
                return ClarityCheck(is_clear=False, assumptions=[], reasoning="x",
                                    questions=["Remote or on-site?"])
            return super().__call__(schema, system, user)

    install(monkeypatch, OnlyOptional(), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t12"}}
    g.invoke(REQ, cfg)
    assert not g.get_state(cfg).next and g.get_state(cfg).values["brief"]


def test_vague_answers_stop_after_max_rounds_and_record_assumption(monkeypatch):
    class AlwaysAmbiguous(FakeLLM):
        def __call__(self, schema, system, user):
            if schema is ClarityCheck:
                return ClarityCheck(is_clear=False, questions=["Which field?"], assumptions=["Software"], reasoning="x")
            return super().__call__(schema, system, user)

    install(monkeypatch, AlwaysAmbiguous(), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t3"}}
    g.invoke(REQ, cfg)
    for _ in range(config.MAX_CLARIFY_ROUNDS):
        assert g.get_state(cfg).next == ("clarify",)
        g.invoke(Command(resume=["not sure"]), cfg)
    snap = g.get_state(cfg)
    assert not snap.next and snap.values["brief"]                      # proceeded, did not loop forever
    assert any("ambiguous" in a for a in snap.values["brief"]["run_notes"]["assumptions"])


def test_too_few_postings_broadens_at_most_twice_then_continues(monkeypatch):
    calls = install(monkeypatch, FakeLLM(), [5, 5, 5, 5])
    # fresh FakeToolModel each fetch attempt
    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: FakeToolModel())
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t4"}}
    g.invoke(REQ, cfg)
    v = g.get_state(cfg).values
    assert v["fetch_attempt"] == 3                                     # 1 try + 2 retries, no more
    assert calls["n"] == 3
    assert v["brief"]["run_notes"]["broadened"] is True
    assert v["plan"]["max_days_old"] > 30
    assert any("Fewer than" in w for w in v["brief"]["run_notes"]["warnings"])
    assert v["brief"]["run_notes"]["postings_relevant"] == 15          # kept what it had (3 x 5)


def test_enough_postings_after_one_broaden(monkeypatch):
    install(monkeypatch, FakeLLM(), [10, 40])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t5"}}
    g.invoke(REQ, cfg)
    assert g.get_state(cfg).values["fetch_attempt"] == 2


def test_api_errors_do_not_crash_and_zero_results_is_reported(monkeypatch):
    install(monkeypatch, FakeLLM(), [None])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t6"}}
    g.invoke(REQ, cfg)
    b = g.get_state(cfg).values["brief"]
    assert b["hiring_outlook"]["rating"] == "Insufficient data"
    assert any("jobs API" in w for w in b["run_notes"]["warnings"])


def test_model_that_skips_tool_calls_triggers_direct_fetch(monkeypatch):
    install(monkeypatch, FakeLLM(), [50])
    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: FakeToolModel(make_calls=False))
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t7"}}
    g.invoke(REQ, cfg)
    v = g.get_state(cfg).values
    assert v["brief"]["run_notes"]["postings_relevant"] == 100         # target 60 -> 2 pages x 50 from the fake API
    assert any("no tool calls" in w for w in v["brief"]["run_notes"]["warnings"])


def test_large_result_set_is_batched_in_parallel(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 10)
    install(monkeypatch, FakeLLM(), [120])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t8"}}
    g.invoke(REQ, cfg)
    v = g.get_state(cfg).values
    assert len(v["batch_results"]) == 120                              # 12 batches merged via reducer
    assert v["brief"]["run_notes"]["postings_analysed"] == 120


def test_narrative_failure_falls_back_to_template(monkeypatch):
    install(monkeypatch, FakeLLM(fail_narrative=True), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t9"}}
    g.invoke(REQ, cfg)
    b = g.get_state(cfg).values["brief"]
    assert b["hiring_outlook"]["rating"] == "Competitive"
    assert any("narrative generation failed" in w for w in b["run_notes"]["warnings"])


def test_plan_approval_pause_applies_user_edits(monkeypatch):
    install(monkeypatch, FakeLLM(), [50])
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t10"}}
    g.invoke({**REQ, "approve_plan": True}, cfg)
    snap = g.get_state(cfg)
    assert snap.next == ("approve_plan",)
    assert snap.tasks[0].interrupts[0].value["plan"]["max_days_old"] == 30
    g.invoke(Command(resume={"max_days_old": 60}), cfg)
    v = g.get_state(cfg).values
    assert v["plan"]["max_days_old"] == 60 and v["brief"]


def test_store_remembers_currency_across_runs(monkeypatch):
    install(monkeypatch, FakeLLM(), [50])
    g = build_graph()
    g.invoke({"request": {"role": "Software Engineer", "location": "Texas", "currency": "EUR"}},
             {"configurable": {"thread_id": "s1", "user_id": "u1"}})
    g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}},
             {"configurable": {"thread_id": "s2", "user_id": "u1"}})
    v = g.get_state({"configurable": {"thread_id": "s2", "user_id": "u1"}}).values
    assert v["request"]["currency"] == "EUR"
    assert any("saved currency preference (EUR)" in a for a in v["brief"]["run_notes"]["assumptions"])
