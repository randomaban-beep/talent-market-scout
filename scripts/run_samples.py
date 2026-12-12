"""Generate the two required sample runs with the real APIs (needs OPENAI_API_KEY + Adzuna keys).

    python scripts/run_samples.py

Run 1 goes straight through; run 2 is ambiguous and pauses. Answers for the pause are given
below so the run is reproducible; edit them if you like.
"""
from pathlib import Path

from talent_scout.cli import run, save

ROOT = Path(__file__).resolve().parent.parent / "samples"

print("== Sample 1: clear request ==")
v = run({"role": "Data Analyst", "location": "Bangalore"}, ask=lambda p: [])
save(v, str(ROOT / "01_clear_data_analyst_bangalore"))

print("== Sample 2: ambiguous request ==")
ANSWERS = ["Software engineer (backend)", "Austin and the surrounding metro area"]


def scripted(payload):
    print("Agent asked:", payload["questions"])
    return (ANSWERS + ["no preference"] * 3)[: len(payload["questions"])]


v = run({"role": "Engineer", "location": "Texas"}, ask=scripted)
save(v, str(ROOT / "02_ambiguous_engineer_texas"))
print("Done. Check samples/ and read the briefs before submitting.")
