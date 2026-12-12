"""The jobs API exposed as a LangChain tool (Adzuna).

The tool never raises: failures come back as a readable message plus an artifact
with an `error` field, so the model (and the graph) can react instead of crashing.
"""
from __future__ import annotations

import time
from typing import Optional

import requests
from langchain_core.tools import tool

from . import analysis, config

PAGE_SIZE = 50
MAX_PAGES = 4


class AdzunaError(Exception):
    pass


def _http_get(url: str, params: dict) -> dict:
    """GET with timeout and bounded retries on 429 / 5xx / network errors."""
    last: Optional[str] = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=15)
        except requests.RequestException as e:
            last = f"network error: {e.__class__.__name__}"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = "invalid JSON in response"
            elif r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(int(retry_after), 10))
                    continue
            else:
                raise AdzunaError(f"HTTP {r.status_code}: {r.text[:120]}")
        time.sleep(2 ** attempt)
    raise AdzunaError(f"gave up after 3 attempts ({last})")


def _normalise(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": analysis.clean_text(r.get("title")),
        "company": analysis.clean_text((r.get("company") or {}).get("display_name")) or "Unknown",
        "location": analysis.clean_text((r.get("location") or {}).get("display_name")),
        "created": r.get("created"),
        "description": analysis.clean_text(r.get("description")),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_is_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "url": r.get("redirect_url"),
        "category": (r.get("category") or {}).get("label"),
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    distance_km: int = 10,
    pages: int = 1,
) -> tuple[str, dict]:
    """Search live job postings on Adzuna for one job title in one place.

    Args:
        what: Job title or keywords, e.g. "data analyst".
        where: City, state or region WITHOUT the country, e.g. "Bangalore" or "Texas". Empty = whole country.
        country: Two-letter Adzuna country code (us, gb, in, au, ca, de, fr, sg, ...).
        max_days_old: Only postings created within this many days.
        distance_km: Search radius around `where`.
        pages: Number of result pages to fetch (50 postings each, max 4).
    """
    app_id, app_key = config.adzuna_credentials()
    artifact: dict = {"postings": [], "total": None, "error": None,
                      "query": {"what": what, "where": where, "country": country,
                                "max_days_old": max_days_old, "distance_km": distance_km}}
    country = (country or "").lower()
    if country not in config.COUNTRY_CURRENCY:
        artifact["error"] = f"unsupported country '{country}'"
        return f"ERROR: unsupported country code '{country}'. Use one of {sorted(config.COUNTRY_CURRENCY)}.", artifact
    if not app_id or not app_key:
        artifact["error"] = "missing Adzuna credentials"
        return "ERROR: ADZUNA_APP_ID / ADZUNA_APP_KEY are not set.", artifact

    pages = min(max(int(pages), 1), MAX_PAGES)
    for page in range(1, pages + 1):
        params = {
            "app_id": app_id, "app_key": app_key, "results_per_page": PAGE_SIZE,
            "what": what, "max_days_old": max_days_old, "sort_by": "date",
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
            params["distance"] = distance_km
        try:
            data = _http_get(f"{config.ADZUNA_BASE}/{country}/search/{page}", params)
        except AdzunaError as e:
            artifact["error"] = str(e)
            break
        artifact["total"] = data.get("count", artifact["total"])
        results = data.get("results") or []
        artifact["postings"].extend(_normalise(r) for r in results)
        if len(results) < PAGE_SIZE:
            break

    n = len(artifact["postings"])
    msg = f"Fetched {n} postings for '{what}' in '{where or country}' (API reports {artifact['total']} total matches)."
    if artifact["error"]:
        msg += f" Stopped early: {artifact['error']}."
    return msg, artifact
