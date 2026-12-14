"""Pydantic schemas for structured inputs, intermediate outputs, and the final MarketBrief."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Normalized hiring request from the user."""

    role: str = Field(..., description="Target job role or title, e.g. 'Data Analyst'")
    location: str = Field(..., description="Target city, state, or country, e.g. 'Bangalore'")
    seniority: str | None = Field(default=None, description="Optional seniority level (e.g. Junior, Senior)")
    work_mode: Literal["remote", "on-site", "hybrid", "any"] = Field(
        default="any", description="Preferred work arrangement"
    )
    currency: str | None = Field(default=None, description="Preferred currency code, e.g. USD, INR, GBP")


class ClarificationAssessment(BaseModel):
    """LLM assessment of whether the hiring request is clear enough to search."""

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to run a targeted job search.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted clarifying questions if is_clear is False.",
    )
    reason: str = Field(..., description="Brief explanation of why the request is clear or ambiguous.")


class SearchPlan(BaseModel):
    """Structured plan for querying the jobs API."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="1-5 job title variants to search for.",
    )
    location: str = Field(..., description="Location string to pass to the jobs API.")
    country_code: str = Field(
        default="us",
        description="2-letter ISO country code for Adzuna (e.g. 'us', 'in', 'gb', 'ca', 'au').",
    )
    date_range_days: int = Field(
        default=30,
        ge=1,
        le=90,
        description="How many days back to search for postings.",
    )
    target_postings: int = Field(
        default=40,
        ge=10,
        le=250,
        description="Target number of unique postings to gather.",
    )
    reasoning: str = Field(default="", description="Short rationale for the chosen search parameters.")


class JobPosting(BaseModel):
    """Normalized job posting from Adzuna or another jobs API."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str = "USD"
    annual_salary_min: float | None = None
    annual_salary_max: float | None = None
    description: str = ""
    redirect_url: str = ""


class BatchAnalysis(BaseModel):
    """Structured analysis of a single batch of job postings."""

    batch_index: int
    posting_count: int
    recent_14d_count: int = 0
    top_employers: dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of employer name to posting count in this batch.",
    )
    skills_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Canonical skill name -> number of postings in this batch mentioning it.",
    )
    annual_salaries_mid: list[float] = Field(
        default_factory=list,
        description="Normalized annual midpoint salaries for postings that disclose pay.",
    )
    disclosed_pay_count: int = 0
    currency: str = "USD"
    notes: list[str] = Field(default_factory=list)


ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]


class MarketInsight(BaseModel):
    """A single evidence-backed finding in the market brief."""

    dimension: Literal["Demand & volume", "Compensation", "Skills"]
    finding: str = Field(..., description="Concise, specific finding backed by numbers.")
    confidence: ConfidenceLevel = Field(
        ...,
        description="High (>=25 postings, consistent), Medium (10-24 or mixed), Low (<10 or thin).",
    )
    evidence_count: int = Field(..., ge=0, description="Number of postings supporting this insight.")


class Recommendations(BaseModel):
    """Actionable recommendations for the client's job campaign."""

    suggested_title: str
    salary_band: str
    top_skills: list[str] = Field(..., min_length=1, max_length=10)


class RunNotes(BaseModel):
    """Audit trail of the agent run."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: str | None = None
    postings_analysed: int = 0
    retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 sentences summarizing the market for this role and location.")
    insights: list[MarketInsight] = Field(..., min_length=3)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    hiring_outlook_reason: str = Field(..., description="One-line reason for the hiring outlook.")
    run_notes: RunNotes
