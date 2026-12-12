"""Pydantic schemas.

Two families:
  * LLM-facing models (ClarityCheck, SearchPlan, RefinedRequest, BatchExtraction, BriefNarrative)
    have no defaults so they convert cleanly to OpenAI strict structured-output schemas.
  * Output models (MarketBrief and friends) are assembled in code from deterministic
    statistics plus a small LLM-written narrative.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]


# --------------------------------------------------------------------------- input
class HiringRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = None
    work_mode: Optional[str] = None   # remote / hybrid / on-site
    currency: Optional[str] = None    # ISO code, e.g. INR
    notes: Optional[str] = None


# --------------------------------------------------------------------- LLM-facing
class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if the request is specific enough to search.")
    questions: list[str] = Field(description="0-3 short clarifying questions (empty if clear).")
    assumptions: list[str] = Field(description="Interpretation you would use if you had to proceed now.")
    reasoning: str = Field(description="One sentence on why the request is or is not clear.")


class RefinedRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]
    notes: Optional[str]


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-4 job titles as they appear in job ads, primary first.")
    where: str = Field(description="Location string for the Adzuna 'where' parameter (city/state, no country).")
    country: str = Field(description="Two-letter Adzuna country code, e.g. us, gb, in.")
    max_days_old: int
    distance_km: int
    target_postings: int
    currency: str = Field(description="ISO currency code used for pay in this market.")
    rationale: str


class PostingExtraction(BaseModel):
    id: str
    is_relevant: bool = Field(description="True only if the posting hires for the target role.")
    skills: list[str] = Field(description="Hard skills, tools, technologies, certifications (max 12).")
    seniority: Literal["intern", "junior", "mid", "senior", "lead_or_above", "unspecified"]
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"]


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    suggested_title: str = Field(description="Best job title to advertise, taken from titles seen in the data.")
    outlook_rating: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line justifying the rating.")


# ------------------------------------------------------------------------- output
class QA(BaseModel):
    question: str
    answer: str


class Insight(BaseModel):
    category: str
    statement: str
    confidence: Confidence
    postings_count: int


class SalaryBand(BaseModel):
    currency: str
    period: str = "annual"
    low: float      # 25th percentile
    median: float
    high: float     # 75th percentile
    postings_with_salary: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str] = []


class HiringOutlook(BaseModel):
    # "Insufficient data" is only used when zero relevant postings were found.
    rating: Literal["Favourable", "Competitive", "Hard to fill", "Insufficient data"]
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = []
    postings_fetched: int = 0
    postings_unique: int = 0
    postings_title_matched: int = 0
    postings_analysed: int = 0
    postings_relevant: int = 0
    search_attempts: int = 0
    broadened: bool = False
    assumptions: list[str] = []
    warnings: list[str] = []


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
