from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.config import AppConfig, ColumnConfig, CortexSearchConfig
from src.cortex_search import (
    CortexFacets,
    SearchFilters,
    build_cortex_facets_query,
    build_cortex_filter,
    build_cortex_scoring_config,
    clean_text,
    create_snowflake_session,
    cortex_results_to_frame,
    load_cortex_facets,
    load_source_claim_search_text,
    query_cortex_search,
)


def cortex_config() -> AppConfig:
    return AppConfig(
        snowflake_table="CLAIMS",
        columns=ColumnConfig(
            claim_id="claim_id",
            description="claim_description",
            line_of_business="line_of_business",
            claim_type="claim_type",
            cause_of_loss="cause_of_loss",
            damaged_object="damaged_object",
            country="country",
            claim_status="claim_status",
            loss_date="loss_date",
            reserve_amount="reserve_amount",
            paid_amount="paid_amount",
            currency="currency",
            policy_type="policy_type",
        ),
        cortex_search=CortexSearchConfig(
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )


def test_build_cortex_filter_composes_equality_ranges_and_exclusion() -> None:
    filters = SearchFilters(
        equality={"country": "DE", "claim_type": "Water", "cause_of_loss": "Leakage"},
        loss_year_range=(2023, 2025),
        reserve_amount_range=(1000.0, None),
        paid_amount_range=(None, 500.0),
    )

    result = build_cortex_filter(
        filters,
        cortex_config().columns,
        exclude_claim_id="C-1",
    )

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
    assert "cause_of_loss" not in str(result)


def test_cortex_results_preserve_rank_and_component_scores() -> None:
    frame = cortex_results_to_frame(
        [
            {
                "CLAIM_ID": "C-2",
                "CLAIM_DESCRIPTION": "Pipe leakage",
                "DAMAGED_OBJECT": "Warehouse",
                "CAUSE_OF_LOSS": "Burst pipe",
                "@scores": {
                    "cosine_similarity": 0.81,
                    "text_match": 2.4,
                    "reranker_score": 0.7,
                },
            },
            {"claim_id": "C-1", "claim_description": "Water damage"},
        ],
        cortex_config().columns,
    )

    assert frame["claim_id"].tolist() == ["C-2", "C-1"]
    assert frame["cortex_rank"].tolist() == [1, 2]
    assert frame.iloc[0]["cortex_cosine_similarity"] == pytest.approx(0.81)
    assert frame.iloc[0]["cortex_text_match"] == pytest.approx(2.4)
    assert frame.iloc[0]["description"] == "Pipe leakage"
    assert "final_score" not in frame


def test_clean_text_collapses_whitespace_and_handles_missing() -> None:
    assert clean_text("  Wasser\n\nschaden\t in   Halle  ") == "Wasser schaden in Halle"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_build_cortex_facets_query_uses_one_aggregate_query() -> None:
    query = build_cortex_facets_query(cortex_config())

    assert query.startswith("SELECT ARRAY_AGG(DISTINCT line_of_business)")
    assert 'AS "country_values"' in query
    assert 'MIN(YEAR(loss_date)) AS "loss_year_min"' in query
    assert "FROM CLAIMS" in query
    assert "TRIM(TO_VARCHAR(claim_description)) <> ''" in query
    assert "TRIM(TO_VARCHAR(damaged_object)) <> ''" in query
    assert "TRIM(TO_VARCHAR(cause_of_loss)) <> ''" in query
    assert " OR " in query


def test_build_cortex_facets_query_uses_only_configured_source_columns() -> None:
    config = AppConfig(
        snowflake_table="CUSTOM_CLAIMS",
        columns=ColumnConfig(
            claim_id="CASE_KEY",
            description="LOSS_NARRATIVE",
            damaged_object="DAMAGED_ASSET",
            cause_of_loss="LOSS_CAUSE",
        ),
        cortex_search=CortexSearchConfig(
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )

    query = build_cortex_facets_query(config)

    assert "FROM CUSTOM_CLAIMS" in query
    assert "TO_VARCHAR(LOSS_NARRATIVE)" in query
    assert "TO_VARCHAR(DAMAGED_ASSET)" in query
    assert "TO_VARCHAR(LOSS_CAUSE)" in query
    assert "claim_description" not in query


@pytest.mark.parametrize(
    ("mode", "expected_weights"),
    [
        ("Keyword", {"texts": 1, "vectors": 0, "reranker": 1}),
        ("Semantic", {"texts": 0, "vectors": 1, "reranker": 1}),
        ("Hybrid", {"texts": 1, "vectors": 1, "reranker": 1}),
    ],
)
def test_build_cortex_scoring_config_maps_modes(mode, expected_weights) -> None:
    config = build_cortex_scoring_config(mode, rerank=True)

    assert config == {"weights": expected_weights}


def test_build_cortex_scoring_config_disables_reranker() -> None:
    config = build_cortex_scoring_config("Hybrid", rerank=False)

    assert config["weights"]["reranker"] == 0
    assert config["reranker"] == "none"


def test_build_cortex_scoring_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown Cortex Search mode"):
        build_cortex_scoring_config("Unknown", rerank=True)


class FakeQuery:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_pandas(self) -> pd.DataFrame:
        return self.frame


class FakeSession:
    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        self.frame = frame if frame is not None else pd.DataFrame()
        self.calls = []

    def sql(self, query: str, params=None) -> FakeQuery:
        self.calls.append((query, params))
        return FakeQuery(self.frame)


def test_create_snowflake_session_uses_streamlit_connection(monkeypatch) -> None:
    session = FakeSession()
    calls = []

    class FakeConnection:
        def session(self):
            return session

    monkeypatch.setattr(
        "streamlit.connection",
        lambda name: calls.append(name) or FakeConnection(),
    )

    assert create_snowflake_session() is session
    assert calls == ["snowflake"]


def test_load_cortex_facets_parses_values(monkeypatch) -> None:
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
    assert "cause_of_loss_values" not in session.calls[0][0]


def test_load_source_claim_search_text_combines_fields(monkeypatch) -> None:
    session = FakeSession(
        pd.DataFrame(
            [
                {
                    "description": "Warehouse pipe leakage",
                    "damaged_object": "Stored goods",
                    "cause_of_loss": "Burst pipe",
                }
            ]
        )
    )
    monkeypatch.setattr("src.cortex_search.create_snowflake_session", lambda: session)

    result = load_source_claim_search_text(cortex_config(), "C-9")

    assert result == "Warehouse pipe leakage\nStored goods\nBurst pipe"
    assert 'AS "description"' in session.calls[0][0]
    assert 'AS "damaged_object"' in session.calls[0][0]
    assert 'AS "cause_of_loss"' in session.calls[0][0]
    assert session.calls[0][1] == ["C-9"]


def test_query_cortex_search_calls_service(monkeypatch) -> None:
    session = FakeSession()
    calls = []
    config = AppConfig(
        snowflake_table="CUSTOM_CLAIMS",
        columns=ColumnConfig(
            claim_id="CASE_KEY",
            description="LOSS_NARRATIVE",
            damaged_object="DAMAGED_ASSET",
            cause_of_loss="LOSS_CAUSE",
            country="COUNTRY_CODE",
        ),
        cortex_search=CortexSearchConfig(
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )

    class FakeService:
        def search(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                results=[{"CASE_KEY": "C-2", "LOSS_NARRATIVE": "Pipe leakage"}],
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
        config,
        "water leakage",
        filters=SearchFilters(equality={"country": "DE"}),
        limit=7,
        search_field="damaged_object",
        mode="Keyword",
        rerank=False,
    )

    assert result.request_id == "request-123"
    assert result.frame["claim_id"].tolist() == ["C-2"]
    assert result.frame["description"].tolist() == ["Pipe leakage"]
    assert calls[0]["multi_index_query"] == {
        "DAMAGED_ASSET": [{"text": "water leakage"}]
    }
    assert "query" not in calls[0]
    assert calls[0]["filter"] == {"@eq": {"COUNTRY_CODE": "DE"}}
    assert calls[0]["limit"] == 7
    assert calls[0]["columns"][:4] == [
        "CASE_KEY",
        "LOSS_NARRATIVE",
        "DAMAGED_ASSET",
        "LOSS_CAUSE",
    ]
    assert calls[0]["scoring_config"]["weights"] == {
        "texts": 1,
        "vectors": 0,
        "reranker": 0,
    }
    assert calls[0]["scoring_config"]["reranker"] == "none"


def test_query_cortex_search_surfaces_service_failure(monkeypatch) -> None:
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
