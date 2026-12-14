"""Unit tests for salary normalization, deduplication, and graph routing."""

from scout_agent.graph import route_after_fetch, route_after_intake
from scout_agent.schemas import JobPosting
from scout_agent.tools.jobs_api import deduplicate_postings, normalize_annual_salary


def test_normalize_annual_salary():
    assert normalize_annual_salary(50.0, 60.0) == (104000.0, 124800.0)
    assert normalize_annual_salary(500.0, 600.0) == (130000.0, 156000.0)
    assert normalize_annual_salary(90000.0, 110000.0) == (90000.0, 110000.0)
    assert normalize_annual_salary(None, None) == (None, None)


def test_deduplicate_postings():
    p1 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p2 = JobPosting(id="1", title="Data Analyst", company="Acme", location="Bangalore")
    p3 = JobPosting(id="2", title="data analyst", company="acme", location="bangalore")
    p4 = JobPosting(id="3", title="Senior Data Analyst", company="Acme", location="Bangalore")
    res = deduplicate_postings([p1, p2, p3, p4])
    assert len(res) == 2
    assert [p.id for p in res] == ["1", "3"]


def test_route_after_intake():
    assert route_after_intake({"is_clear": True}) == "plan_search"
    assert route_after_intake({"is_clear": False}) == "clarify"


def test_route_after_fetch_retries_and_send():
    assert route_after_fetch({"postings": [], "min_postings_threshold": 10, "retry_count": 0}) == "broaden_search"
    assert route_after_fetch({"postings": [], "min_postings_threshold": 10, "retry_count": 2}) == "merge_and_write_brief"
    postings = [JobPosting(id=str(i), title="DA") for i in range(120)]
    sends = route_after_fetch({"postings": postings, "min_postings_threshold": 10, "retry_count": 0})
    assert isinstance(sends, list)
    assert len(sends) == 3  # 50 + 50 + 20
