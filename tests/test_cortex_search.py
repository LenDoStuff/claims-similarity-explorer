from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.config import AppConfig, CortexSearchConfig
from src.cortex_search import (
    CortexFacets,
    build_cortex_facets_query,
    build_cortex_filter,
    cortex_results_to_frame,
    load_cortex_facets,
    load_source_claim_description,
    query_cortex_search,
)
from src.similarity_search import SearchFilters


def cortex_config() -> AppConfig:
    return AppConfig(
        snowflake_table="CLAIMS",
        cortex_search=CortexSearchConfig(
            enabled=True,
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )


def test_build_cortex_filter_composes_equality_ranges_and_exclusion() -> None:
    filters = SearchFilters(
        equality={"country": "DE", "claim_type": "Water"},
        loss_year_range=(2023, 2025),
        reserve_amount_range=(1000.0, None),
        paid_amount_range=(None, 500.0),
    )

    result = build_cortex_filter(filters, exclude_claim_id="C-1")

    assert result == {
        "@and": [
            {"@eq": {"claim_type": "Water"}},
            {"@eq": {"country": "DE"}},
            {"@gte": {"loss_year": 2023}},
            {"@lte": {"loss_year": 2025}},
            {"@gte": {"reserve_amount": 1000.0}},
            {"@lte": {"paid_amount": 500.0}},
            {"@not": {"@primarykey": {"claim_id": "C-1"}}},
        ]
    }


def test_cortex_results_preserve_rank_and_component_scores() -> None:
    frame = cortex_results_to_frame(
        [
            {
                "CLAIM_ID": "C-2",
                "DOCUMENT": "Pipe leakage",
                "@scores": {
                    "cosine_similarity": 0.81,
                    "text_match": 2.4,
                    "reranker_score": 0.7,
                },
            },
            {"claim_id": "C-1", "document": "Water damage"},
        ]
    )

    assert frame["claim_id"].tolist() == ["C-2", "C-1"]
    assert frame["cortex_rank"].tolist() == [1, 2]
    assert frame.iloc[0]["cortex_cosine_similarity"] == pytest.approx(0.81)
    assert frame.iloc[0]["cortex_text_match"] == pytest.approx(2.4)
    assert "final_score" not in frame


def test_build_cortex_facets_query_uses_one_aggregate_query() -> None:
    query = build_cortex_facets_query(cortex_config())

    assert query.startswith("SELECT ARRAY_AGG(DISTINCT line_of_business)")
    assert 'AS "country_values"' in query
    assert 'MIN(YEAR(loss_date)) AS "loss_year_min"' in query
    assert "FROM CLAIMS" in query
    assert "TRIM(TO_VARCHAR(claim_description)) <> ''" in query


class FakeQuery:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_pandas(self) -> pd.DataFrame:
        return self.frame


class FakeSession:
    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        self.frame = frame if frame is not None else pd.DataFrame()
        self.calls = []
        self.closed = False

    def sql(self, query: str, params=None) -> FakeQuery:
        self.calls.append((query, params))
        return FakeQuery(self.frame)

    def close(self) -> None:
        self.closed = True


def test_load_cortex_facets_parses_values_and_closes_session(monkeypatch) -> None:
    session = FakeSession(
        pd.DataFrame(
            [
                {
                    "line_of_business_values": ["Property", None, "Motor"],
                    "loss_year_min": 2022,
                    "loss_year_max": 2025,
                    "reserve_amount_min": 100.0,
                    "reserve_amount_max": 5000.0,
                }
            ]
        )
    )
    monkeypatch.setattr("src.cortex_search.create_snowflake_session", lambda: session)

    facets = load_cortex_facets(cortex_config())

    assert facets == CortexFacets(
        options={"line_of_business": ["Motor", "Property"]},
        ranges={"loss_year": (2022, 2025), "reserve_amount": (100.0, 5000.0)},
    )
    assert len(session.calls) == 1
    assert session.closed


def test_load_source_claim_description_binds_id_and_closes_session(monkeypatch) -> None:
    session = FakeSession(pd.DataFrame([{"document": "Warehouse pipe leakage"}]))
    monkeypatch.setattr("src.cortex_search.create_snowflake_session", lambda: session)

    result = load_source_claim_description(cortex_config(), "C-9")

    assert result == "Warehouse pipe leakage"
    assert session.calls[0][1] == ["C-9"]
    assert session.closed


def test_query_cortex_search_calls_service_and_closes_session(monkeypatch) -> None:
    session = FakeSession()
    calls = []

    class FakeService:
        def search(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                results=[{"claim_id": "C-2", "document": "Pipe leakage"}],
                request_id="request-123",
            )

    service = FakeService()
    root = SimpleNamespace(
        databases={
            "CLAIMS_DB": SimpleNamespace(
                schemas={
                    "SEARCH": SimpleNamespace(
                        cortex_search_services={"CLAIMS_SERVICE": service}
                    )
                }
            )
        }
    )
    monkeypatch.setattr("src.cortex_search.create_snowflake_session", lambda: session)
    monkeypatch.setattr("src.cortex_search.create_cortex_root", lambda _: root)

    result = query_cortex_search(
        cortex_config(),
        "water leakage",
        filters=SearchFilters(equality={"country": "DE"}),
        limit=7,
    )

    assert result.request_id == "request-123"
    assert result.frame["claim_id"].tolist() == ["C-2"]
    assert calls[0]["query"] == "water leakage"
    assert calls[0]["filter"] == {"@eq": {"country": "DE"}}
    assert calls[0]["limit"] == 7
    assert calls[0]["columns"][:2] == ["claim_id", "document"]
    assert session.closed


def test_query_cortex_search_closes_session_when_service_fails(monkeypatch) -> None:
    session = FakeSession()

    class FailingService:
        def search(self, **_kwargs):
            raise RuntimeError("service unavailable")

    root = SimpleNamespace(
        databases={
            "CLAIMS_DB": SimpleNamespace(
                schemas={
                    "SEARCH": SimpleNamespace(
                        cortex_search_services={"CLAIMS_SERVICE": FailingService()}
                    )
                }
            )
        }
    )
    monkeypatch.setattr("src.cortex_search.create_snowflake_session", lambda: session)
    monkeypatch.setattr("src.cortex_search.create_cortex_root", lambda _: root)

    with pytest.raises(RuntimeError, match="service unavailable"):
        query_cortex_search(cortex_config(), "query", filters=SearchFilters(), limit=5)

    assert session.closed
