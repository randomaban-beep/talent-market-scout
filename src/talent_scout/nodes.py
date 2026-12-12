"""Graph nodes and routing functions.

Rule of thumb used throughout: a node returns only the state keys it changes,
and any failure of an LLM/API step degrades to a safe default plus an entry in
`errors` instead of raising.
"""
from __future__ import annotations

import logging
import math
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import analysis, config, llm, prompts
from .models import (BatchExtraction, BriefNarrative, ClarityCheck, HiringRequest,
                     RefinedRequest, SearchPlan)
from .state import BatchInput, ScoutState
from .tools import search_jobs

log = logging.getLogger(__name__)

# Questions about optional details are dropped: the search works without them.
OPTIONAL_Q = re.compile(r"senior|junior|seniority|experience level|level of|remote|on-?site|hybrid|"
                        r"work mode|currency|salary|pay range|full-?time|part-?time", re.I)


# =========================================================================== intake
def intake(state: ScoutState, config: RunnableConfig, store: BaseStore) -> dict:
    req = HiringRequest(**state["request"])
    updates = {"role": analysis.clean_text(req.role), "location": analysis.clean_text(req.location)}
    assumptions: list[str] = []
    if store is not None:
        user_id = (config.get("configurable") or {}).get("user_id", "default")
        ns = ("preferences", str(user_id))
        if req.currency:
            cur = req.currency.strip().upper()
            updates["currency"] = cur
            store.put(ns, "defaults", {"currency": cur})
        else:
            saved = store.get(ns, "defaults")
            if saved and saved.value.get("currency"):
                updates["currency"] = saved.value["currency"]
                assumptions.append(f"Applied saved currency preference ({updates['currency']}) from memory.")
    clean = req.model_copy(update=updates)
    return {"request": clean.model_dump(), "clarify_round": 0, "fetch_attempt": 0, "assumptions": assumptions}


# ====================================================================== clarification
def assess_clarity(state: ScoutState) -> dict:
    try:
        c = llm.structured(
            ClarityCheck, prompts.CLARITY_SYSTEM,
            prompts.clarity_user(state["request"], state.get("qa_history", []), state.get("clarify_round", 0)))
        data = c.model_dump()
        # Code-level guard: the prompt forbids optional-detail questions but models still ask them.
        data["questions"] = [q.strip() for q in data["questions"]
                             if q.strip() and not OPTIONAL_Q.search(q)][:3]
        if not data["questions"]:
            data["is_clear"] = True
        return {"clarity": data}
    except llm.StructuredOutputError as e:
        return {"clarity": {"is_clear": True, "questions": [], "reasoning": "clarity check failed",
                            "assumptions": ["Clarity check failed; used the request as written."]},
                "errors": [f"clarity check: {e}"]}


def route_clarity(state: ScoutState) -> str:
    """Routing decision 1: is the request clear enough, or must we pause and ask?"""
    if state["clarity"]["is_clear"] or state.get("clarify_round", 0) >= config.MAX_CLARIFY_ROUNDS:
        return "plan_search"
    return "clarify"


def clarify(state: ScoutState) -> dict:
    """Human-in-the-loop pause #1. On resume this node re-runs from the top, so it does nothing
    expensive or side-effecting before interrupt()."""
    questions = state["clarity"]["questions"][:3]
    answers = interrupt({"type": "clarify", "questions": questions, "request": state["request"]})
    if isinstance(answers, str):
        answers = [answers]
    if isinstance(answers, dict):
        answers = [answers.get(q, "") for q in questions]
    answers = [str(a).strip() or "(no answer)" for a in list(answers)[: len(questions)]]
    answers += ["(no answer)"] * (len(questions) - len(answers))
    return {"qa_history": [{"question": q, "answer": a} for q, a in zip(questions, answers)],
            "clarify_round": state.get("clarify_round", 0) + 1}


def apply_answers(state: ScoutState) -> dict:
    n = len(state["clarity"]["questions"][:3])
    latest = state["qa_history"][-n:] if n else []
    try:
        r = llm.structured(RefinedRequest, prompts.REFINE_SYSTEM, prompts.refine_user(state["request"], latest))
        return {"request": r.model_dump()}
    except llm.StructuredOutputError as e:
        req = dict(state["request"])
        extra = "; ".join(f"{qa['question']} -> {qa['answer']}" for qa in latest)
        req["notes"] = ((req.get("notes") or "") + " " + extra).strip()
        return {"request": req, "errors": [f"refine request: {e}"]}


# ================================================================================ plan
def plan_search(state: ScoutState) -> dict:
    req, assumptions = state["request"], []
    c = state.get("clarity", {})
    if not c.get("is_clear"):
        assumptions.append("Request stayed ambiguous after the allowed clarification rounds; proceeding with the "
                           "most likely reading.")
    assumptions += [a for a in c.get("assumptions", []) if a]
    errors = []
    try:
        plan = llm.structured(SearchPlan, prompts.PLAN_SYSTEM,
                              prompts.plan_user(req, state.get("qa_history", []))).model_dump()
    except llm.StructuredOutputError as e:
        plan = analysis.fallback_plan(req)
        errors.append(f"search planning: {e}")
        assumptions.append("Used a deterministic search plan because LLM planning failed.")
    return {"plan": analysis.sanitize_plan(plan, req), "assumptions": assumptions, "errors": errors}


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if state.get("approve_plan") else "fetch_postings"


def approve_plan(state: ScoutState) -> dict:
    """Human-in-the-loop pause #2 (optional): approve or edit the search plan before spending API calls."""
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if isinstance(decision, dict) and decision:
        edits = decision.get("plan", decision)
        try:
            merged = analysis.sanitize_plan({**state["plan"], **edits}, state["request"])
            return {"plan": merged, "assumptions": ["Search plan was edited by the user before fetching."]}
        except (ValueError, TypeError) as e:
            return {"errors": [f"ignored invalid plan edits: {e}"]}
    return {}


# =============================================================================== fetch
def fetch_postings(state: ScoutState) -> dict:
    """The model decides how to call the search_jobs tool (which title, how many pages)."""
    plan, attempt = state["plan"], state.get("fetch_attempt", 0) + 1
    variants = plan["title_variants"]
    per_variant = math.ceil(plan["target_postings"] / max(len(variants), 1))
    collected, log_rows, errors = list(state.get("postings", [])), [], []

    def run_call(call: dict):
        result = search_jobs.invoke(call)            # ToolMessage with .artifact
        art = getattr(result, "artifact", None) or {}
        collected.extend(art.get("postings", []))
        log_rows.append({"attempt": attempt, "query": art.get("query", call.get("args")),
                         "returned": len(art.get("postings", [])), "total_matches": art.get("total"),
                         "error": art.get("error")})
        if art.get("error"):
            errors.append(f"jobs API ({(art.get('query') or {}).get('what')}): {art['error']}")
        return result

    tool_llm = llm.chat_model().bind_tools([search_jobs])
    messages = [SystemMessage(content=prompts.FETCH_SYSTEM),
                HumanMessage(content=prompts.fetch_user(plan, attempt, per_variant))]
    calls = 0
    try:
        for _ in range(config.MAX_TOOL_ROUNDS):
            ai = tool_llm.invoke(messages)
            messages.append(ai)
            if not ai.tool_calls:
                break
            for tc in ai.tool_calls:
                if calls >= config.MAX_TOOL_CALLS:
                    break
                calls += 1
                messages.append(run_call(tc))
            if calls >= config.MAX_TOOL_CALLS:
                break
    except Exception as e:  # noqa: BLE001 - model/tool-calling failure must not kill the run
        errors.append(f"fetch agent: {e}")

    if calls == 0:   # model never called the tool: run the plan directly so the run still works
        errors.append("Model made no tool calls; executed the search plan directly.")
        pages = min(max(math.ceil(per_variant / 50), 1), 4)
        for v in variants:
            run_call({"name": "search_jobs", "id": f"fallback-{v}", "type": "tool_call",
                      "args": {"what": v, "where": plan["where"], "country": plan["country"],
                               "max_days_old": plan["max_days_old"], "distance_km": plan["distance_km"],
                               "pages": pages}})

    return {"postings": analysis.dedupe(collected), "fetch_attempt": attempt,
            "search_log": log_rows, "errors": errors}


def route_after_fetch(state: ScoutState):
    """Routing decision 2: enough postings? If not, broaden (max 2 retries); otherwise fan out to analysis."""
    plan, attempt = state["plan"], state["fetch_attempt"]
    matched = analysis.select_for_analysis(state["postings"], plan["title_variants"], config.MAX_ANALYSED)
    if len(matched) < config.MIN_POSTINGS and attempt - 1 < config.MAX_BROADEN_RETRIES:
        return "broaden"
    if not matched:
        return "aggregate"
    req = state["request"]
    return [Send("analyse_batch", BatchInput(
        batch=[{"id": p["id"], "title": p["title"], "company": p["company"], "location": p["location"],
                "text": p["description"][:1500]} for p in matched[i:i + config.BATCH_SIZE]],
        role=req["role"], seniority=req.get("seniority")))
        for i in range(0, len(matched), config.BATCH_SIZE)]


def broaden(state: ScoutState) -> dict:
    """Deterministic widening ladder; every change is recorded as an assumption."""
    plan, n = dict(state["plan"]), state["fetch_attempt"]
    notes = []
    if n == 1:
        plan["max_days_old"] = min(max(plan["max_days_old"] * 3, 90), 365)
        extra = [t for t in analysis.simplify_titles(plan["title_variants"])
                 if t.lower() not in {v.lower() for v in plan["title_variants"]}]
        plan["title_variants"] = (plan["title_variants"] + extra)[:6]
        notes.append(f"Too few postings: widened the date window to {plan['max_days_old']} days"
                     + (f" and added title variants {extra}." if extra else "."))
    else:
        plan["max_days_old"] = min(max(plan["max_days_old"] * 2, 180), 365)
        plan["distance_km"] = max(plan["distance_km"] * 5, 50)
        notes.append(f"Still too few postings: widened to {plan['max_days_old']} days and a {plan['distance_km']} km radius.")
    return {"plan": plan, "assumptions": notes}


# ============================================================================ analysis
def analyse_batch(payload: BatchInput) -> dict:
    """One parallel branch (spawned with Send): extract relevance/skills/seniority for one batch."""
    batch = payload["batch"]
    ids = {p["id"] for p in batch}
    results: dict[str, dict] = {}
    errors: list[str] = []
    pending = batch
    for _ in range(2):          # second pass retries postings the model skipped
        try:
            out = llm.structured(BatchExtraction, prompts.EXTRACT_SYSTEM,
                                 prompts.extract_user(payload["role"], payload.get("seniority"), pending))
        except llm.StructuredOutputError as e:
            errors.append(f"batch extraction: {e}")
            break
        for it in out.items:
            if it.id in ids and it.id not in results:
                results[it.id] = it.model_dump()
        pending = [p for p in batch if p["id"] not in results]
        if not pending:
            break
    if pending:
        errors.append(f"{len(pending)} of {len(batch)} postings in a batch could not be analysed")
    return {"batch_results": list(results.values()), "errors": errors}


def aggregate(state: ScoutState) -> dict:
    plan, postings = state["plan"], state.get("postings", [])
    matched = analysis.select_for_analysis(postings, plan["title_variants"], config.MAX_ANALYSED)
    counts = {"fetched": sum(r["returned"] for r in state.get("search_log", [])),
              "unique": len(postings), "title_matched": len(matched)}
    stats = analysis.compute_stats(matched, state.get("batch_results", []), counts, plan["currency"])
    return {"stats": stats}


# ================================================================================ brief
def write_brief(state: ScoutState) -> dict:
    req, plan, stats = state["request"], state["plan"], state["stats"]
    c = stats["counts"]
    warnings = list(dict.fromkeys(state.get("errors", [])))
    assumptions = list(dict.fromkeys(state.get("assumptions", [])))
    assumptions.append("Hiring outlook is a heuristic based on demand-side signals only; no candidate-supply data was available.")
    if stats["salary"]["n_converted_from_hourly_or_monthly"]:
        assumptions.append(f"{stats['salary']['n_converted_from_hourly_or_monthly']} salaries were converted "
                           "from hourly/monthly to annual using fixed heuristics.")
    if stats["salary"]["discarded"].get("predicted"):
        assumptions.append("Adzuna-predicted salaries were excluded; only employer-stated pay is used.")
    if c["unanalysed"]:
        warnings.append(f"{c['unanalysed']} postings could not be analysed and were excluded from all counts.")
    if c["unique"] < config.MIN_POSTINGS or c["relevant"] < config.MIN_POSTINGS:
        warnings.append(f"Fewer than {config.MIN_POSTINGS} relevant postings were found; treat findings as directional.")

    insights = analysis.build_insights(stats, req["location"], plan) if c["relevant"] else []
    top_skills = [s["skill"] for s in stats["skills"]["top"][:6]]
    sal = stats["salary"]
    band = ({"currency": sal["currency"], "period": "annual", "low": sal["p25"], "median": sal["median"],
             "high": sal["p75"], "postings_with_salary": sal["n_disclosed"]}
            if sal["n_disclosed"] >= 5 else None)

    if c["relevant"] == 0:
        narrative = {"summary": f"No relevant postings for '{req['role']}' in {req['location']} were found in the "
                                "searched window, so no market conclusions can be drawn.",
                     "suggested_title": req["role"], "rating": "Insufficient data",
                     "reason": "Zero relevant postings: demand is either absent or the search was too narrow."}
    else:
        try:
            n = llm.structured(BriefNarrative, prompts.NARRATIVE_SYSTEM,
                               prompts.narrative_user(req, stats, insights, plan, assumptions + warnings,
                                                      analysis.narrative_signals(stats)))
            narrative = {"summary": n.summary, "suggested_title": n.suggested_title,
                         "rating": n.outlook_rating, "reason": n.outlook_reason}
        except llm.StructuredOutputError as e:
            warnings.append(f"narrative generation failed, used template text: {e}")
            narrative = {"summary": f"Found {c['relevant']} relevant postings for '{req['role']}' in "
                                    f"{req['location']}. See the insights below for details.",
                         "suggested_title": req["role"], "rating": "Competitive",
                         "reason": "Default rating: automated narrative step failed; review manually."}

    brief = {
        "request": req, "summary": narrative["summary"], "insights": insights,
        "recommendations": {"suggested_title": narrative["suggested_title"], "salary_band": band,
                            "top_skills": top_skills},
        "hiring_outlook": {"rating": narrative["rating"], "reason": narrative["reason"]},
        "run_notes": {
            "questions_and_answers": state.get("qa_history", []),
            "postings_fetched": c["fetched"], "postings_unique": c["unique"],
            "postings_title_matched": c["title_matched"], "postings_analysed": c["analysed"] - c["unanalysed"],
            "postings_relevant": c["relevant"], "search_attempts": state.get("fetch_attempt", 1),
            "broadened": state.get("fetch_attempt", 1) > 1, "assumptions": assumptions, "warnings": warnings},
    }
    from .models import MarketBrief          # validate the final shape before returning
    brief = MarketBrief.model_validate(brief).model_dump()
    return {"brief": brief, "brief_markdown": analysis.render_markdown(brief)}
