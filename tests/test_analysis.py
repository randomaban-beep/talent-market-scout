import pytest

from talent_scout import analysis


def test_clean_text_strips_html():
    assert analysis.clean_text("Senior <strong>Data</strong>  Analyst") == "Senior Data Analyst"


def test_title_matching_ignores_seniority_and_plural():
    assert analysis.title_matches("Senior Data Analyst II", "Data Analyst")
    assert analysis.title_matches("Data Analysts", "Data Analyst")
    assert not analysis.title_matches("Data Engineer", "Data Analyst")


def test_dedupe_by_id_and_by_content():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme Inc", "location": "Bangalore"}
    b = {"id": "1", "title": "Other", "company": "X", "location": "Y"}          # same id
    c = {"id": "2", "title": "data analyst", "company": "ACME INC", "location": "bangalore"}  # same content
    d = {"id": "3", "title": "Data Analyst", "company": "Beta", "location": "Bangalore"}
    assert [p["id"] for p in analysis.dedupe([a, b, c, d])] == ["1", "3"]


def test_generic_phrases_are_not_skills():
    for s in ("Data Analysis", "Data Science", "Data Management", "Software Architecture",
              "Software Engineering", "debugging", "Actionable Insights", "AI", "Software Applications"):
        assert analysis.canonical_skill(s) == ""


def test_narrative_signals_do_not_claim_concentration_on_small_samples():
    base = {"counts": {"relevant": 8}, "employers": {"top5_share": 62, "distinct": 8}}
    assert analysis.narrative_signals(base)["employer_concentration"].startswith("not meaningful")
    big = {"counts": {"relevant": 100}, "employers": {"top5_share": 20, "distinct": 60}}
    assert analysis.narrative_signals(big)["employer_concentration"] == "low"
    assert analysis.narrative_signals({"counts": {"relevant": 100}, "employers": {"top5_share": 70, "distinct": 9}}
                                      )["employer_concentration"] == "high"


def test_skill_variants_merge():
    assert analysis.canonical_skill("Postgres") == analysis.canonical_skill("PostgreSQL") == "PostgreSQL"
    assert analysis.canonical_skill("ms excel") == "Excel"
    assert analysis.canonical_skill("PyTorch") == "PyTorch"


@pytest.mark.parametrize("smin,smax,cur,predicted,expected_note,expect_none", [
    (50_000, 70_000, "USD", False, None, False),
    (30, 40, "USD", False, "hourly", False),
    (None, None, "USD", False, "missing", True),
    (60_000, 80_000, "USD", True, "predicted", True),
    (100, 900_000, "USD", False, "inconsistent", True),
    (50_000, 90_000, "INR", False, "monthly", False),
    (600_000, 900_000, "INR", False, None, False),
    (1, 2, "USD", False, "out_of_range", True),      # 1.5/hr -> 3,120/yr, below plausible floor
])
def test_normalize_salary(smin, smax, cur, predicted, expected_note, expect_none):
    mid, note = analysis.normalize_salary(smin, smax, cur, predicted)
    assert (mid is None) == expect_none
    if expect_none or expected_note:
        assert note == expected_note


def test_hourly_converted_to_annual():
    mid, _ = analysis.normalize_salary(30, 40, "USD")
    assert mid == 35 * 2080


def test_confidence_thresholds_and_dispersion():
    assert analysis.confidence_for(30) == "High"
    assert analysis.confidence_for(29) == "Medium"
    assert analysis.confidence_for(10) == "Medium"
    assert analysis.confidence_for(9) == "Low"
    assert analysis.confidence_for(40, dispersion=2.5) == "Medium"   # wide spread downgrades
    assert analysis.confidence_for(5, dispersion=3.0) == "Low"


def _posting(i, company="Acme", smin=None, smax=None, pred=False):
    return {"id": str(i), "title": "Data Analyst", "company": company, "location": "Bangalore",
            "created": "2026-12-01T00:00:00Z", "salary_min": smin, "salary_max": smax,
            "salary_is_predicted": pred}


def test_compute_stats_counts_skills_once_per_posting_and_excludes_predicted_pay():
    posts = [_posting(1, "Acme Inc", 500_000, 700_000), _posting(2, "ACME Ltd", 600_000, 800_000),
             _posting(3, "Beta", 1, 2, pred=True), _posting(4, "Gamma")]
    ext = [
        {"id": "1", "is_relevant": True, "skills": ["Postgres", "PostgreSQL", "SQL"], "seniority": "mid", "work_mode": "remote"},
        {"id": "2", "is_relevant": True, "skills": ["SQL", "Excel"], "seniority": "mid", "work_mode": "unspecified"},
        {"id": "3", "is_relevant": True, "skills": ["SQL"], "seniority": "unspecified", "work_mode": "unspecified"},
        {"id": "4", "is_relevant": False, "skills": ["Java"], "seniority": "unspecified", "work_mode": "unspecified"},
    ]
    s = analysis.compute_stats(posts, ext, {"fetched": 4, "unique": 4, "title_matched": 4}, "INR")
    assert s["counts"]["relevant"] == 3
    skills = {x["skill"]: x["postings"] for x in s["skills"]["top"]}
    assert skills["PostgreSQL"] == 1 and skills["SQL"] == 3         # variants merged, once per posting
    assert "Java" not in skills                                      # irrelevant posting ignored
    assert s["salary"]["n_disclosed"] == 2 and s["salary"]["median"] == 650_000
    assert s["salary"]["disclosure_rate"] == 67
    assert s["employers"]["top"][0] == {"name": "Acme Inc", "postings": 2}   # company suffix variants merged


def test_compute_stats_handles_zero_postings():
    s = analysis.compute_stats([], [], {"fetched": 0, "unique": 0, "title_matched": 0}, "USD")
    assert s["counts"]["relevant"] == 0 and s["salary"]["median"] is None and s["skills"]["top"] == []


def test_sanitize_plan_clamps_bad_values():
    p = analysis.sanitize_plan({"title_variants": ["", "Data Analyst", "data analyst"], "where": "",
                                "country": "xx", "max_days_old": 9999, "distance_km": -4,
                                "target_postings": 1, "currency": "inr"},
                               {"role": "Data Analyst", "location": "Bangalore", "currency": None})
    assert p["title_variants"] == ["Data Analyst"]
    assert p["country"] == "in" and p["where"] == "Bangalore"
    assert p["max_days_old"] == 365 and p["distance_km"] == 0 and p["target_postings"] == 20
    assert p["currency"] == "INR"


def test_build_insights_small_sample_and_singular_posting():
    posts = [_posting(1, "Acme Inc", 500_000, 700_000), _posting(2, "Beta")]
    ext = [
        {"id": "1", "is_relevant": True, "skills": ["SQL"], "seniority": "mid", "work_mode": "remote"},
        {"id": "2", "is_relevant": True, "skills": ["SQL"], "seniority": "mid", "work_mode": "onsite"},
    ]
    stats = analysis.compute_stats(posts, ext, {"fetched": 2, "unique": 2, "title_matched": 2}, "INR")
    ins = {i["category"]: i["statement"] for i in analysis.build_insights(stats, "Bangalore", {"max_days_old": 30})}
    assert "too small to measure concentration" in ins["Top employers"]
    assert "from 1 posting with employer-stated pay" in ins["Compensation"]
