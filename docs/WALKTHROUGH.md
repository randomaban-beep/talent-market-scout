# Demo walkthrough plan (2-3 minutes)

1. **Graph (30s).** Show `graph.py`. Name the two conditional edges (`route_clarity`,
   `route_after_fetch`), the loop back from `apply_answers`, the `broaden` loop, and the `Send` fan-out.
2. **State (20s).** Show `state.py`. Explain why `qa_history`, `search_log`, `batch_results`,
   `assumptions` and `errors` use `operator.add` (parallel branches and loops append, never overwrite).
3. **Pause and resume (40s).** Run `python -m talent_scout "Engineer" "Texas"`. Show the questions,
   answer them, and point at `clarify` in `nodes.py` plus `Command(resume=...)` and the shared
   `thread_id` in `cli.py`. Mention why nothing expensive sits before `interrupt()`.
4. **Tool calling (30s).** Show `tools.py`: `@tool(response_format="content_and_artifact")`, retries,
   never raises. Show the model-bound loop in `fetch_postings` and the direct-execution fallback.
5. **Numbers and structure (30s).** Show `analysis.compute_stats` and `MarketBrief`. Say that the LLM
   writes prose but every figure is computed in code, and show the confidence thresholds.
6. **Honest limits (15s).** Truncated descriptions, unvalidated relevance, heuristic outlook.

## Questions to be ready for

- Why TypedDict state with dicts rather than Pydantic objects? (checkpoint serialisation)
- What happens to a node that calls `interrupt()` when it resumes? (re-runs from the top)
- Why `Send` for analysis, and how are branch results merged? (reducer on `batch_results`)
- Why compute stats in code? (traceability, no invented numbers)
- How do you handle >200 postings? (batches of 25, capped at 400 analysed)
- What if the model never calls the tool, or the API returns 429? (fallback fetch; retries; error artifact)
- Why are 30 and 10 the confidence thresholds? (sample-size rule of thumb; pay-spread downgrade)
- What would break first with 10x traffic? (in-memory checkpointer, sequential per-title fetches)
