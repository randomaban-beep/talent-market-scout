"""Command-line runner that handles both human-in-the-loop pauses.

    python -m talent_scout "Data Analyst" "Bangalore"
    python -m talent_scout "Engineer" "Texas" --approve-plan --out samples/ambiguous
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from .graph import build_graph


def pending_interrupt(graph, config):
    """Return the payload of the interrupt the run is paused on, or None."""
    for task in graph.get_state(config).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def ask_cli(payload: dict):
    if payload["type"] == "clarify":
        print("\nThe agent needs a bit more detail:")
        return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
    print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
    raw = input("Press Enter to approve, or paste JSON edits (e.g. {\"max_days_old\": 60}): ").strip()
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        print("Could not parse edits; approving the plan as is.")
        return {}


def run(request: dict, approve_plan: bool = False, ask=ask_cli, thread_id: str | None = None) -> dict:
    graph = build_graph()
    cfg = {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}
    graph.invoke({"request": request, "approve_plan": approve_plan}, cfg)
    while (payload := pending_interrupt(graph, cfg)) is not None:
        graph.invoke(Command(resume=ask(payload)), cfg)      # resumes the same thread from the pause
    return graph.get_state(cfg).values


def save(values: dict, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(values["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(values["brief_markdown"], encoding="utf-8")
    (out / "questions.json").write_text(
        json.dumps(values.get("qa_history", []), indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Talent Market Scout agent")
    ap.add_argument("role")
    ap.add_argument("location")
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", dest="work_mode")
    ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--out", help="directory to write brief.json, brief.md, questions.json")
    a = ap.parse_args()
    req = {"role": a.role, "location": a.location, "seniority": a.seniority,
           "work_mode": a.work_mode, "currency": a.currency}
    values = run(req, approve_plan=a.approve_plan)
    print("\n" + values["brief_markdown"])
    if a.out:
        save(values, a.out)
        print(f"Saved to {a.out}/")


if __name__ == "__main__":
    main()
