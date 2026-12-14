"""Adzuna Jobs API LangChain tool and posting normalization utilities."""

from __future__ import annotations

import os
from typing import Any

import httpx
from langchain_core.tools import tool

from scout_agent.schemas import JobPosting

COUNTRY_CURRENCY = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "sg": "SGD",
}


def normalize_annual_salary(
    salary_min: float | None,
    salary_max: float | None,
) -> tuple[float | None, float | None]:
    """Normalize hourly/daily/monthly-looking salaries to annual equivalents.

    Heuristic:
    - < 200: assumed hourly (x 2,080 hours/year)
    - 200..1,500: assumed daily (x 260 days/year)
    - >= 1,500: assumed annual
    """
    def _to_annual(val: float | None) -> float | None:
        if val is None or val <= 0:
            return None
        if val < 200:
            return round(val * 2080, 2)
        if val < 1500:
            return round(val * 260, 2)
        return round(val, 2)

    return _to_annual(salary_min), _to_annual(salary_max)


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID and normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for p in postings:
        if p.id in seen_ids:
            continue
        key = (
            p.title.strip().lower(),
            p.company.strip().lower(),
            p.location.strip().lower(),
        )
        if key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        unique.append(p)

    return unique


def _parse_adzuna_item(item: dict[str, Any], country_code: str) -> JobPosting:
    s_min = item.get("salary_min")
    s_max = item.get("salary_max")
    ann_min, ann_max = normalize_annual_salary(s_min, s_max)
    company = (item.get("company") or {}).get("display_name") or "Unknown"
    location = (item.get("location") or {}).get("display_name") or "Unknown"

    return JobPosting(
        id=str(item.get("id", "")),
        title=item.get("title") or "Untitled",
        company=company,
        location=location,
        created=item.get("created"),
        salary_min=s_min,
        salary_max=s_max,
        salary_is_predicted=bool(item.get("salary_is_predicted", False)),
        currency=COUNTRY_CURRENCY.get(country_code.lower(), "USD"),
        annual_salary_min=ann_min,
        annual_salary_max=ann_max,
        description=(item.get("description") or "")[:1500],
        redirect_url=item.get("redirect_url") or "",
    )


@tool
def search_jobs_adzuna(
    query: str,
    location: str,
    country_code: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> dict[str, Any]:
    """Search real job postings using the Adzuna Jobs API.

    Args:
        query: Job title or keywords (e.g. 'Data Analyst').
        location: City, state, or region (e.g. 'Bangalore' or 'Austin, TX').
        country_code: 2-letter Adzuna country code ('us', 'in', 'gb', 'ca', 'au').
        max_days_old: Maximum age of postings in days (1-90).
        results_per_page: Number of results per page (1-50).
        page: 1-based page number.

    Returns:
        Dictionary with 'postings' (list of normalized dicts), 'total_count', and 'error' (if any).
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {
            "postings": [],
            "total_count": 0,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
        }

    cc = country_code.lower().strip() or "us"
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "max_days_old": max(1, min(max_days_old, 90)),
        "results_per_page": max(1, min(results_per_page, 50)),
        "content-type": "application/json",
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url, params=params)
            if resp.status_code == 429:
                return {"postings": [], "total_count": 0, "error": "Adzuna API rate limit (429) reached."}
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException:
        return {"postings": [], "total_count": 0, "error": f"Adzuna API timeout for query='{query}'."}
    except httpx.HTTPError as exc:
        return {"postings": [], "total_count": 0, "error": f"Adzuna API HTTP error: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"postings": [], "total_count": 0, "error": f"Unexpected error: {exc}"}

    raw_results = data.get("results") or []
    postings = [_parse_adzuna_item(item, cc).model_dump() for item in raw_results]
    return {
        "postings": postings,
        "total_count": int(data.get("count", len(postings))),
        "error": None,
    }
