# Write-up: Talent Market Scout Agent

## Architecture

The agent is an explicit LangGraph `StateGraph` over a typed state (`ScoutState`, a `TypedDict`).
State holds plain dicts so the checkpointer only serialises JSON. Fields that several nodes or parallel
branches write to (`qa_history`, `search_log`, `batch_results`, `assumptions`, `errors`) use an
`operator.add` reducer; everything else is last-write-wins.

Flow: `intake -> assess_clarity -> (clarify -> apply_answers -> assess_clarity)* -> plan_search ->
[approve_plan] -> fetch_postings -> (broaden -> fetch_postings)* -> analyse_batch x N -> aggregate ->
write_brief`. The two routing decisions are conditional edges in the graph, not `if` statements inside
nodes: `route_clarity` (clear vs ask) and `route_after_fetch` (enough postings vs broaden, max twice).

The key design choice is the split of responsibilities. The LLM reads each posting and extracts
relevance, skills, seniority and work mode (structured output), and writes the summary, title and
outlook. Everything numeric (counts, recency, employer shares, salary median and quartiles, skill
frequencies, confidence tags) is computed in Python from the fetched postings, so each figure can be
traced to rows in the data and the model cannot invent a number. Analysis fans out with the `Send` API,
one branch per batch of 25 postings, and a reducer merges the results.

Tool calling: the Adzuna API is a `@tool` (`search_jobs`) bound to the model. The model chooses which
title variants to query and how many pages. The tool returns a short message to the model and the
structured postings as an artifact, never raising on failure.

## Human-in-the-loop

The graph pauses in `clarify` using `interrupt({questions, request})`. The run is checkpointed
(`MemorySaver`) under a `thread_id`; the caller sees the pending questions via `get_state`, collects
answers and calls `invoke(Command(resume=answers), same_config)`. The node then returns from
`interrupt()` with the answers, they are written to state, an LLM step merges them into the request,
and the clarity check runs again. Because `interrupt()` re-executes its node from the top on resume,
nothing expensive happens before it. Rounds are capped at 2; after that the agent proceeds with the
most likely reading and records it as an assumption, so a vague answer cannot cause an endless loop.
An optional second pause (`approve_plan`) lets the user approve or edit the search plan before any
jobs-API calls are made.

## Failure modes

- Adzuna returns only a snippet of each description, so skill percentages are lower bounds and
  skills mentioned late in a posting are missed.
- Per-posting relevance and skill extraction is an LLM judgement that I have not evaluated against
  human labels; borderline titles can be misclassified.
- Salary data is sparse and Adzuna does not state the pay period; hourly/monthly handling is a
  magnitude heuristic that can be wrong near the thresholds.
- The hiring outlook uses demand-side signals only. Without supply data, "Hard to fill" vs
  "Competitive" is a judgement and not a measurement.
- The title pre-filter can drop valid postings with unusual wording, and broadening is a fixed ladder
  rather than adaptive.
- Memory is in-process (`MemorySaver` and `InMemoryStore`), so paused runs and saved currency
  preferences do not survive a process restart.
- In my Bangalore "Data Analyst" sample run, 36 postings passed the title pre-filter (above the
  30-posting threshold, so broadening did not trigger), yet only 6 were confirmed relevant after LLM
  extraction and none disclosed salary—showing that a pre-filter gate can mask low post-filter
  yield. Similarly, the Austin "Software Engineer" run had 23 confirmed-relevant postings out of
  51 analysed (7 with disclosed pay), keeping overall confidence at Medium/Low.

## What's next

- Persist checkpoints and long-term store (SQLite/Postgres saver and store) so paused runs and
  user preferences such as currency survive process restarts.
- Pull fuller job descriptions from a second source or the posting URL where terms allow.
- Evaluate extraction against a small hand-labelled set and tune prompts from the errors.
- Let the model propose how to broaden the search, with the deterministic ladder as a guard.
- Add supply-side data (for example, public labour statistics) to ground the hiring outlook.
- Stream node progress in the UI.
