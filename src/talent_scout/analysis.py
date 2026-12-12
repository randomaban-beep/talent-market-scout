"""Deterministic analysis helpers.

Every number in the final brief is computed here, in plain Python, from the
postings that were actually fetched. The LLM is only used to (a) read each
posting and extract skills/relevance and (b) write the narrative around the
numbers. This is what makes "every number traces back to real postings" true.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from . import config

TAG_RE = re.compile(r"<[^>]+>")


def clean_text(s: Optional[str]) -> str:
    """Strip HTML tags (Adzuna wraps matched words in <strong>) and collapse whitespace."""
    return re.sub(r"\s+", " ", TAG_RE.sub("", s or "")).strip()


# --------------------------------------------------------------------------- titles
STOP = {
    "a", "an", "the", "and", "or", "of", "for", "in", "at", "to", "with",
    "senior", "junior", "sr", "jr", "lead", "principal", "staff", "associate",
    "intern", "trainee", "i", "ii", "iii",
}


def _tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9+#.]+", (text or "").lower()):
        t = t.strip(".")
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        if t:
            out.append(t)
    return out


def _core(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in STOP]


def title_matches(title: str, variant: str) -> bool:
    """Cheap pre-filter: every non-seniority word of the variant appears in the title."""
    core = set(_core(variant))
    if not core:
        return True
    return core <= set(_tokens(title))


def title_matches_any(title: str, variants: list[str]) -> bool:
    return any(title_matches(title, v) for v in variants) if variants else True


def simplify_titles(variants: list[str]) -> list[str]:
    """Drop seniority words so a retry searches the broader family of titles."""
    out = []
    for v in variants:
        words = [w for w in v.split() if w.lower().strip(".") not in STOP]
        s = " ".join(words).strip()
        if s and s.lower() != v.lower():
            out.append(s)
    return out


# ------------------------------------------------------------------------- dedupe
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicates by id first, then by (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    out = []
    for p in postings:
        pid = str(p.get("id", ""))
        key = (_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", "")))
        if pid in seen_ids or key in seen_keys:
            continue
        seen_ids.add(pid)
        seen_keys.add(key)
        out.append(p)
    return out


def select_for_analysis(postings: list[dict], variants: list[str], cap: int) -> list[dict]:
    """Postings that pass the title pre-filter, capped for cost. Used by routing AND aggregation."""
    return [p for p in postings if title_matches_any(p.get("title", ""), variants)][:cap]


# ------------------------------------------------------------------------- skills
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "golang": "Go", "go": "Go", "go lang": "Go",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "scikit-learn": "scikit-learn",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "sql server": "SQL Server", "ms sql server": "SQL Server", "mssql": "SQL Server",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "react": "React", "reactjs": "React", "react.js": "React",
    "py": "Python", "python3": "Python", "python": "Python",
    "sql": "SQL", "t-sql": "SQL", "tsql": "SQL", "pl/sql": "SQL",
    "tableau": "Tableau", "looker": "Looker", "dbt": "dbt",
    "ci/cd": "CI/CD", "cicd": "CI/CD",
    "gen ai": "Generative AI", "genai": "Generative AI", "generative ai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "large language models": "LLMs",
}


# Safety net behind the prompt: generic phrases that are activities, not skills.
GENERIC_SKILLS = {
    "data analysis", "analytics", "data analytics", "data management", "data science",
    "debugging", "automation", "actionable insights", "design specifications",
    "software applications", "software architecture", "software engineering",
    "ai", "reporting", "communication", "problem solving", "teamwork", "data",
    "software development", "business intelligence",
}


def canonical_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip().strip(".,;:()"))
    if not s or s.lower() in GENERIC_SKILLS:
        return ""
    key = s.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    # keep original casing if the model already used meaningful capitals (e.g. "PyTorch")
    if any(c.isupper() for c in s[1:]):
        return s
    return s.title() if len(s) > 4 else s.upper() if s.isalpha() and len(s) <= 3 else s.title()


# ------------------------------------------------------------------------- salary
HOURS_PER_YEAR = 2080
DEFAULT_BOUNDS = (10_000, 1_000_000)
CURRENCY_BOUNDS = {
    "INR": (100_000, 50_000_000),
    "MXN": (30_000, 10_000_000),
    "ZAR": (30_000, 10_000_000),
    "BRL": (10_000, 5_000_000),
    "PLN": (10_000, 3_000_000),
}
HOURLY_MAX = {"INR": 2_000}   # default 500
MONTHLY_INR_RANGE = (10_000, 200_000)


def normalize_salary(smin, smax, currency: str, predicted: bool = False) -> tuple[Optional[float], Optional[str]]:
    """Return (annual midpoint, note). Note says why a value was dropped or converted."""
    if predicted:
        return None, "predicted"          # Adzuna's own estimate, not what the employer disclosed
    vals = [float(v) for v in (smin, smax) if v is not None and float(v) > 0]
    if not vals:
        return None, "missing"
    lo, hi = min(vals), max(vals)
    if hi / lo > 5:
        return None, "inconsistent"
    mid = (lo + hi) / 2
    note = None
    cur = (currency or "").upper()
    if mid < HOURLY_MAX.get(cur, 500):
        mid *= HOURS_PER_YEAR
        note = "hourly"
    elif cur == "INR" and MONTHLY_INR_RANGE[0] <= mid < MONTHLY_INR_RANGE[1]:
        mid *= 12
        note = "monthly"
    lo_b, hi_b = CURRENCY_BOUNDS.get(cur, DEFAULT_BOUNDS)
    if not lo_b <= mid <= hi_b:
        return None, "out_of_range"
    return mid, note


def percentile(sorted_vals: list[float], q: float) -> float:
    k = (len(sorted_vals) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


# ------------------------------------------------------------------------ employers
_SUFFIX = re.compile(r"\b(inc|ltd|llc|llp|pvt|private|limited|corp|corporation|co|plc|gmbh)\b\.?", re.I)


def norm_company(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _SUFFIX.sub("", (name or "").lower())).strip()


# --------------------------------------------------------------------------- stats
def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max((now - dt).total_seconds() / 86400, 0.0)


def compute_stats(
    analysed: list[dict],
    extractions: list[dict],
    counts: dict,
    currency: str,
    now: Optional[datetime] = None,
) -> dict:
    """All metrics for the brief, derived only from fetched postings + per-posting extractions."""
    now = now or datetime.now(timezone.utc)
    ext = {e["id"]: e for e in extractions}
    relevant = [p for p in analysed if ext.get(p["id"], {}).get("is_relevant")]
    n_rel = len(relevant)
    unanalysed = sum(1 for p in analysed if p["id"] not in ext)

    # recency
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    recency = {
        "n_dated": len(ages),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "pct_within_14d": round(100 * sum(a <= 14 for a in ages) / len(ages)) if ages else None,
    }

    # employers
    by_norm: dict[str, Counter] = {}
    for p in relevant:
        if (p.get("company") or "Unknown") == "Unknown":
            continue
        by_norm.setdefault(norm_company(p["company"]), Counter())[p["company"]] += 1
    emp_rows = sorted(
        ((sum(c.values()), c.most_common(1)[0][0]) for c in by_norm.values()), reverse=True
    )
    top5 = emp_rows[:5]
    employers = {
        "top": [{"name": n, "postings": c} for c, n in top5],
        "top5_postings": sum(c for c, _ in top5),
        "top5_share": round(100 * sum(c for c, _ in top5) / n_rel) if n_rel else None,
        "distinct": len(emp_rows),
    }

    # salary
    mids, discards, hourly = [], Counter(), 0
    for p in relevant:
        mid, note = normalize_salary(
            p.get("salary_min"), p.get("salary_max"), currency, bool(p.get("salary_is_predicted"))
        )
        if mid is None:
            discards[note] += 1
        else:
            mids.append(mid)
            if note in ("hourly", "monthly"):
                hourly += 1
    mids.sort()
    salary: dict = {
        "currency": currency, "period": "annual", "n_disclosed": len(mids),
        "disclosure_rate": round(100 * len(mids) / n_rel) if n_rel else 0,
        "n_converted_from_hourly_or_monthly": hourly,
        "discarded": dict(discards),
        "median": None, "p25": None, "p75": None, "dispersion": None,
    }
    if mids:
        salary.update(
            median=round(statistics.median(mids)),
            p25=round(percentile(mids, 0.25)),
            p75=round(percentile(mids, 0.75)),
        )
        if salary["p25"]:
            salary["dispersion"] = round(salary["p75"] / salary["p25"], 2)

    # skills: one count per posting
    sk = Counter()
    for p in relevant:
        sk.update({canonical_skill(s) for s in ext[p["id"]].get("skills", []) if canonical_skill(s)})
    skills = {
        "n_basis": n_rel,
        # sort by count, then name, so ties are deterministic across runs
        "top": [{"skill": s, "postings": c, "share": round(100 * c / n_rel)}
                for s, c in sorted(sk.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
        if n_rel else [],
    }

    seniority = Counter(ext[p["id"]].get("seniority", "unspecified") for p in relevant)
    work_mode = Counter(ext[p["id"]].get("work_mode", "unspecified") for p in relevant)

    return {
        "counts": {**counts, "analysed": len(analysed), "relevant": n_rel, "unanalysed": unanalysed},
        "recency": recency, "employers": employers, "salary": salary, "skills": skills,
        "seniority": dict(seniority), "work_mode": dict(work_mode),
    }


def narrative_signals(stats: dict) -> dict:
    """Facts the narrative step may rely on, so the LLM does not guess at them."""
    n, emp = stats["counts"]["relevant"], stats["employers"]
    if n < 20 or emp["top5_share"] is None:
        conc = "not meaningful (fewer than 20 relevant postings)"
    elif emp["top5_share"] >= 60:
        conc = "high"
    elif emp["top5_share"] >= 35:
        conc = "moderate"
    else:
        conc = "low"
    return {"employer_concentration": conc, "top5_employer_share_pct": emp["top5_share"],
            "distinct_employers": emp["distinct"], "relevant_postings": n,
            "sample_size_note": "small, directional only" if n < config.MIN_POSTINGS else "adequate"}


# ---------------------------------------------------------------------- confidence
LEVELS = ["Low", "Medium", "High"]


def confidence_for(n: int, dispersion: Optional[float] = None) -> str:
    """High >= 30 postings, Medium 10-29, Low < 10. Pay with wide spread (p75/p25 > 2) drops one level."""
    level = 2 if n >= config.CONF_HIGH_MIN else 1 if n >= config.CONF_MEDIUM_MIN else 0
    if dispersion is not None and dispersion > config.CONF_DISPERSION_LIMIT:
        level = max(level - 1, 0)
    return LEVELS[level]


def _money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def _ins(category: str, statement: str, n: int, dispersion: Optional[float] = None) -> dict:
    return {"category": category, "statement": statement,
            "confidence": confidence_for(n, dispersion), "postings_count": int(n)}


def build_insights(stats: dict, location: str, plan: dict) -> list[dict]:
    c, rec, emp, sal, sk = stats["counts"], stats["recency"], stats["employers"], stats["salary"], stats["skills"]
    n = c["relevant"]
    out = [_ins(
        "Demand & volume",
        f"{n} relevant postings for this role in {location} over the last {plan.get('max_days_old')} days "
        f"({c['fetched']} fetched, {c['unique']} after de-duplication, {c['analysed']} analysed).", n)]
    if rec["median_age_days"] is not None:
        out.append(_ins(
            "Recency",
            f"Median posting age is {rec['median_age_days']} days; {rec['pct_within_14d']}% were posted in the last 14 days.",
            rec["n_dated"]))
    if emp["top"]:
        names = ", ".join(f"{e['name']} ({e['postings']})" for e in emp["top"])
        if n >= 20:
            emp_stmt = (f"Top hiring employers: {names}. The top 5 account for {emp['top5_share']}% of relevant "
                        f"postings across {emp['distinct']} distinct employers.")
        else:
            emp_stmt = (f"Top hiring employers: {names} (across {emp['distinct']} distinct employers; "
                        "sample too small to measure concentration).")
        out.append(_ins("Top employers", emp_stmt, emp["top5_postings"]))
    if sal["n_disclosed"]:
        p_word = "posting" if sal["n_disclosed"] == 1 else "postings"
        out.append(_ins(
            "Compensation",
            f"Median annual pay {_money(sal['median'], sal['currency'])} (middle 50%: "
            f"{_money(sal['p25'], sal['currency'])} to {_money(sal['p75'], sal['currency'])}), from "
            f"{sal['n_disclosed']} {p_word} with employer-stated pay; {sal['disclosure_rate']}% of relevant postings disclose pay.",
            sal["n_disclosed"], sal["dispersion"]))
    else:
        out.append(_ins("Compensation", "No usable employer-stated salary data in the relevant postings.", 0))
    if sk["top"]:
        top5 = sk["top"][:5]
        listed = ", ".join(f"{s['skill']} ({s['share']}%)" for s in top5)
        out.append(_ins(
            "Skills",
            f"Most requested skills (share of relevant postings, counted once per posting): {listed}. "
            "Counts come from posting text returned by the API, which can be truncated, so treat them as lower bounds.",
            min(s["postings"] for s in top5)))
    for label, key in (("Seniority mix", "seniority"), ("Work mode", "work_mode")):
        dist = {k: v for k, v in stats[key].items() if k != "unspecified"}
        total = sum(dist.values())
        if total:
            parts = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(dist.items(), key=lambda kv: -kv[1]))
            out.append(_ins(label, f"Among postings that state it: {parts}.", total))
    return out


# ------------------------------------------------------------------ plan hygiene
COUNTRY_HINTS = {
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "gurgaon": "in", "gurugram": "in", "noida": "in",
    "texas": "us", "california": "us", "new york": "us", "usa": "us", "united states": "us",
    "london": "gb", "uk": "gb", "united kingdom": "gb", "england": "gb",
    "toronto": "ca", "canada": "ca", "sydney": "au", "australia": "au", "singapore": "sg",
    "berlin": "de", "germany": "de",
}


def infer_country(location: str, currency: Optional[str] = None) -> str:
    loc = (location or "").lower()
    for hint, code in COUNTRY_HINTS.items():
        if hint in loc:
            return code
    if currency:
        for code, cur in config.COUNTRY_CURRENCY.items():
            if cur == currency.upper():
                return code
    return "us"


def fallback_plan(req: dict) -> dict:
    country = infer_country(req.get("location", ""), req.get("currency"))
    return {
        "title_variants": [req.get("role", "")], "where": req.get("location", ""), "country": country,
        "max_days_old": 30, "distance_km": 10, "target_postings": config.TARGET_POSTINGS,
        "currency": req.get("currency") or config.COUNTRY_CURRENCY.get(country, "USD"),
        "rationale": "Deterministic fallback plan (LLM planning unavailable).",
    }


def sanitize_plan(plan: dict, req: dict) -> dict:
    """Clamp whatever the LLM (or the user's edits) produced into safe, supported values."""
    p = dict(plan)
    variants, seen = [], set()
    for v in p.get("title_variants") or []:
        v = clean_text(v)
        if v and v.lower() not in seen:
            seen.add(v.lower())
            variants.append(v)
    p["title_variants"] = variants[:4] or [req.get("role", "")]
    country = (p.get("country") or "").lower()
    if country not in config.COUNTRY_CURRENCY:
        country = infer_country(req.get("location", ""), req.get("currency"))
    p["country"] = country
    p["where"] = clean_text(p.get("where")) or req.get("location", "")
    p["max_days_old"] = min(max(int(p.get("max_days_old") or 30), 1), 365)
    p["distance_km"] = min(max(int(p.get("distance_km") or 10), 0), 200)
    p["target_postings"] = min(max(int(p.get("target_postings") or config.TARGET_POSTINGS), 20), config.MAX_ANALYSED)
    p["currency"] = (req.get("currency") or p.get("currency") or config.COUNTRY_CURRENCY[country]).upper()
    p["rationale"] = p.get("rationale", "")
    return p


# --------------------------------------------------------------------- markdown
def render_markdown(brief: dict) -> str:
    r, rn = brief["request"], brief["run_notes"]
    L = [f"# Talent Market Brief: {r['role']}, {r['location']}", ""]
    meta = [f"{k}: {r[k]}" for k in ("seniority", "work_mode", "currency") if r.get(k)]
    if meta:
        L += ["*" + " | ".join(meta) + "*", ""]
    L += ["## Summary", brief["summary"], "", "## Insights", "",
          "| Category | Insight | Confidence | Postings |", "|---|---|---|---|"]
    for i in brief["insights"]:
        L.append(f"| {i['category']} | {i['statement'].replace('|', '/')} | {i['confidence']} | {i['postings_count']} |")
    rec = brief["recommendations"]
    L += ["", "## Recommendations", f"- **Suggested job title:** {rec['suggested_title']}"]
    sb = rec.get("salary_band")
    if sb:
        L.append(f"- **Salary band ({sb['period']}):** {sb['currency']} {sb['low']:,.0f} to {sb['high']:,.0f} "
                 f"(median {sb['median']:,.0f}; {sb['postings_with_salary']} postings with pay)")
    else:
        L.append("- **Salary band:** not enough disclosed pay to recommend a band")
    L.append("- **Lead the job description with:** " + (", ".join(rec["top_skills"]) or "n/a"))
    o = brief["hiring_outlook"]
    L += ["", "## Hiring outlook", f"**{o['rating']}**: {o['reason']}", "", "## Run notes"]
    if rn["questions_and_answers"]:
        L.append("- Questions asked:")
        L += [f"  - Q: {qa['question']}  \n    A: {qa['answer']}" for qa in rn["questions_and_answers"]]
    else:
        L.append("- No clarifying questions were needed.")
    L.append(f"- Postings: {rn['postings_fetched']} fetched, {rn['postings_unique']} unique, "
             f"{rn['postings_title_matched']} title-matched, {rn['postings_analysed']} analysed, "
             f"{rn['postings_relevant']} confirmed relevant.")
    L.append(f"- Search attempts: {rn['search_attempts']}" + (" (search was broadened)" if rn["broadened"] else ""))
    for a in rn["assumptions"]:
        L.append(f"- Assumption: {a}")
    for w in rn["warnings"]:
        L.append(f"- Warning: {w}")
    return "\n".join(L) + "\n"
