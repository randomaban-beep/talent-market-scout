# Talent Market Scout

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers ask for, and how hard the role is likely to be to fill.

It asks the user when a request is ambiguous, pulls real postings from the Adzuna API through a
LangChain tool, analyses them in parallel batches, and returns the brief as JSON and Markdown.

## How it works

```mermaid
flowchart TD
    A[intake] --> B[assess_clarity]
    B -->|ambiguous| C[/clarify: interrupt/]
    C --> D[apply_answers]
    D --> B
    B -->|clear, or rounds used up| E[plan_search]
    E -->|approve_plan flag| F[/approve_plan: interrupt/]
    E --> G[fetch_postings]
    F --> G
    G -->|too few, retries left| H[broaden]
    H --> G
    G -->|enough, or retries used up| I[analyse_batch x N, parallel via Send]
    I --> J[aggregate]
    G -->|nothing matched| J
    J --> K[write_brief]
```

| Step | Node | What it does |
|---|---|---|
| Intake | `intake` | Validates and cleans the request into typed state |
| Decision 1 | `assess_clarity` + `route_clarity` | LLM judges whether the request is searchable. Ambiguous goes to `clarify`, clear skips it |
| Pause 1 | `clarify` | `interrupt()` with 1-3 questions; resumed with `Command(resume=answers)`; `apply_answers` merges them into the request and the check runs again (max 2 rounds, then proceed with a recorded assumption) |
| Plan | `plan_search` | LLM produces a structured `SearchPlan` (title variants, location, country, date window, target) |
| Pause 2 (optional) | `approve_plan` | With `--approve-plan` / the UI checkbox, the user approves or edits the plan before any API calls |
| Fetch | `fetch_postings` | The model is bound to the `search_jobs` tool and decides which titles to query and how many pages. Results are de-duplicated |
| Decision 2 | `route_after_fetch` | Fewer than `MIN_POSTINGS` (30) title-matched postings and retries left goes to `broaden` (max 2); otherwise continue and say so in the brief |
| Analysis | `analyse_batch` | One parallel branch per batch of 25 postings (`Send` API). LLM extracts relevance, skills, seniority and work mode per posting |
| Stats | `aggregate` | Plain Python computes every number: counts, recency, employers, pay, skills |
| Brief | `write_brief` | Insights and confidence tags are built in code; the LLM writes the summary, suggested title and outlook; output is validated as a Pydantic `MarketBrief` |

### State (`state.py`)

| Field | Purpose |
|---|---|
| `request` | The hiring request (role, location, optional seniority/work mode/currency), updated after clarification |
| `approve_plan` | Switch for the optional second pause |
| `clarity`, `clarify_round` | Latest clarity verdict and how many times we have paused |
| `qa_history` (reducer: add) | Every question asked and answer given, across rounds |
| `plan` | Search plan; `broaden` widens it in place |
| `postings`, `fetch_attempt` | De-duplicated postings accumulated across attempts, and the number of fetch passes |
| `search_log` (add) | One row per jobs-API call: query, rows returned, API-reported total, error |
| `batch_results` (add) | Per-posting extractions; the reducer merges the parallel `Send` branches |
| `stats` | All deterministic metrics |
| `brief`, `brief_markdown` | Final outputs |
| `assumptions`, `errors` (add) | Surface into the brief's run notes |

### Design decisions

- **Numbers come from code, words come from the LLM.** Counts, medians, percentiles, employer
  shares and skill counts are computed in `analysis.py` from the fetched postings. The LLM never
  produces a figure; it only extracts per-posting facts and writes prose around supplied numbers.
- **Skills are counted once per posting**, after merging variants (`Postgres`/`PostgreSQL`) with a
  deterministic alias map applied on top of the LLM's own normalisation.
- **Pay:** only employer-stated salaries are used. Adzuna's `salary_is_predicted` estimates are
  excluded. Hourly values are converted with 2,080 h/year, INR monthly values by x12, and
  implausible values are dropped; every conversion/discard is counted in the run notes.
  The band is the 25th-75th percentile of per-posting midpoints; the median is shown alongside.
- **Confidence tags:** High = 30+ postings behind the insight, Medium = 10-29, Low = under 10.
  Pay insights drop one level if the spread is wide (p75/p25 > 2). 30 is the usual rule of thumb
  for a stable sample statistic; the pay-spread rule stops a large but inconsistent sample from
  being tagged High.
- **Hiring outlook** is a judgement from demand-side signals only (volume, employer spread, skill
  specificity, seniority mix, pay spread). Adzuna has no candidate-supply data, and the brief says so.
- **Pre-filter + LLM relevance:** a cheap title match decides what is analysed and drives the
  "enough postings" decision; the LLM then confirms relevance per posting, and only confirmed
  postings feed the statistics.
- **Graceful degradation:** every LLM step retries (primary model twice, then a fallback model);
  if it still fails the run continues with a deterministic default and a warning in the run notes.
  The jobs tool never raises: it retries 429/5xx/timeouts with backoff and returns an error
  artifact. If the model makes no tool calls, the plan is executed directly.
- **Checkpointing:** `MemorySaver`. A paused run is resumed on the same `thread_id`. Because
  `interrupt()` re-runs its node on resume, `clarify` does nothing expensive before the interrupt.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # then fill in OPENAI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```

Free Adzuna keys: https://developer.adzuna.com/ . The package lives in `src/`, so either install
it (`pip install -e .`) or run with `PYTHONPATH=src`.

## Run

```bash
# CLI (prompts you in the terminal if it needs to ask something)
PYTHONPATH=src python -m talent_scout "Data Analyst" "Bangalore"
PYTHONPATH=src python -m talent_scout "Engineer" "Texas" --approve-plan --out samples/my_run

# Web UI that handles both pauses
PYTHONPATH=src streamlit run app.py

# Regenerate the two sample runs (uses real APIs)
PYTHONPATH=src python scripts/run_samples.py

# Tests (no API keys or network needed; LLM and jobs API are faked)
python -m pytest
```

## Layout

```
src/talent_scout/
  state.py      typed graph state            models.py   Pydantic schemas (LLM-facing and output)
  graph.py      StateGraph wiring            nodes.py    nodes + routing functions
  tools.py      Adzuna @tool                 analysis.py deterministic stats, confidence, rendering
  prompts.py    all prompts                  llm.py      structured-output helper with retry/fallback
  cli.py        CLI that handles pauses
app.py          Streamlit UI                scripts/run_samples.py   sample generator
tests/          unit + end-to-end graph tests with fakes
samples/        the two sample runs
```

## Known limitations

- **Adzuna returns a truncated description** (roughly the first few hundred characters), so skill
  counts are lower bounds. The brief says so in the skills insight. A fuller source would improve this.
- **Posting counts are a sample.** At most `MAX_ANALYSED` (400) postings are analysed; the API's total
  match count is logged in the run notes but not used as a headline figure because matches overlap
  across title variants.
- **Pay** is sparse for many markets (India especially), and the hourly/monthly detection is a
  heuristic by magnitude since Adzuna does not state the pay period.
- **Outlook** is a model judgement from demand signals; it is not validated against time-to-hire data.
- **Location** is whatever Adzuna's `where` + radius understands; a state-wide query ignores the radius.
- **Relevance** is judged per posting by an LLM, and was not evaluated against human labels. The first
  version was too strict (8 of 71 title-matched "Data Analyst" postings confirmed), so the prompt now
  defaults to relevant when a posting is a close variant of the role.
- **The "enough postings" gate counts title-matched postings**, because relevance is only known after the
  LLM analysis. A run can therefore pass the gate and still end with fewer confirmed-relevant postings;
  the brief warns when that happens.
- **De-duplication** collapses postings with the same title, company and location, so genuinely repeated
  openings at one employer count once.
- **Skills** are extracted from snippets, filtered through a stoplist of generic phrases, and merged with an
  alias map; unusual spellings may still be counted separately.
- **Memory is in-process** (`MemorySaver` and `InMemoryStore`): restarting the process loses paused runs and saved user preferences (such as `currency`).
