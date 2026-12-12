"""Typed graph state.

Plain dicts (model_dump output) are stored inside the state so the checkpointer
only ever has to serialise JSON-friendly data. Fields that several nodes (or
parallel Send branches) append to use an `operator.add` reducer.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # --- intake / clarification -------------------------------------------
    request: dict                       # HiringRequest as dict (role, location, ...)
    approve_plan: bool                  # enables the optional second pause
    clarity: dict                       # latest ClarityCheck result
    clarify_round: int                  # how many times we have paused to ask questions
    qa_history: Annotated[list[dict], operator.add]   # [{question, answer}] across rounds

    # --- search -----------------------------------------------------------
    plan: dict                          # SearchPlan as dict (may be widened by `broaden`)
    postings: list[dict]                # de-duplicated postings accumulated across attempts
    fetch_attempt: int                  # number of completed fetch passes (1 = first try)
    search_log: Annotated[list[dict], operator.add]   # one entry per jobs-API call

    # --- analysis ---------------------------------------------------------
    batch_results: Annotated[list[dict], operator.add]  # per-posting extractions from parallel batches
    stats: dict                         # deterministic metrics computed in code

    # --- output / bookkeeping ---------------------------------------------
    brief: dict                         # MarketBrief as dict
    brief_markdown: str
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Payload sent to each parallel `analyse_batch` branch via Send."""
    batch: list[dict]
    role: str
    seniority: str | None
