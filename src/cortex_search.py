from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import AppConfig, ColumnConfig, quote_identifier


CORTEX_SEARCH_FIELDS = (
    "description",
    "damaged_object",
    "cause_of_loss",
)
CORTEX_SEARCH_MODES = ("Keyword", "Semantic", "Hybrid")
CORTEX_CATEGORICAL_FIELDS = (
    "line_of_business",
    "claim_type",
    "country",
    "claim_status",
    "policy_type",
)
CORTEX_RANGE_FIELDS = (
    "loss_year",
    "reserve_amount",
    "paid_amount",
)
SEARCH_FIELD_LABELS = {
    "description": "Claim description",
    "damaged_object": "Damaged object",
    "cause_of_loss": "Cause of loss",
}
SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SearchFilters:
    equality: dict[str, Any] = field(default_factory=dict)
    loss_year_range: tuple[int | None, int | None] = (None, None)
    reserve_amount_range: tuple[float | None, float | None] = (None, None)
    paid_amount_range: tuple[float | None, float | None] = (None, None)


@dataclass(frozen=True)
class CortexSearchResult:
    frame: pd.DataFrame
    request_id: str


@dataclass(frozen=True)
class CortexFacets:
    options: dict[str, list[str]]
    ranges: dict[str, tuple[float | int | None, float | int | None]]


def cortex_return_columns(columns: ColumnConfig) -> list[str]:
    result = [
        columns.claim_id,
        columns.description,
        columns.damaged_object,
        columns.cause_of_loss,
    ]
    for _, field, _ in _optional_column_fields():
        source = getattr(columns, field)
        if source:
            result.append(source)
    if columns.loss_date:
        result.append("loss_year")
    return list(dict.fromkeys(result))


def build_cortex_scoring_config(
    mode: str,
    *,
    rerank: bool,
) -> dict[str, Any]:
    if mode not in CORTEX_SEARCH_MODES:
        raise ValueError(f"Unknown Cortex Search mode: {mode}")

    text_enabled = mode in {"Keyword", "Hybrid"}
    vector_enabled = mode in {"Semantic", "Hybrid"}
    scoring_config: dict[str, Any] = {
        "weights": {
            "texts": int(text_enabled),
            "vectors": int(vector_enabled),
            "reranker": int(rerank),
        },
    }
    if not rerank:
        scoring_config["reranker"] = "none"
    return scoring_config


def build_cortex_filter(
    filters: SearchFilters,
    columns: ColumnConfig,
    *,
    exclude_claim_id: str | None = None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    for field in CORTEX_CATEGORICAL_FIELDS:
        value = filters.equality.get(field)
        source = getattr(columns, field)
        if source and value not in (None, "", "All"):
            clauses.append({"@eq": {source: value}})

    for source, bounds in (
        ("loss_year", filters.loss_year_range),
        (columns.reserve_amount, filters.reserve_amount_range),
        (columns.paid_amount, filters.paid_amount_range),
    ):
        if not source:
            continue
        lower, upper = bounds
        if lower is not None:
            clauses.append({"@gte": {source: lower}})
        if upper is not None:
            clauses.append({"@lte": {source: upper}})

    if exclude_claim_id:
        clauses.append(
            {
                "@not": {
                    "@primarykey": {
                        columns.claim_id: clean_text(exclude_claim_id),
                    }
                }
            }
        )
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"@and": clauses}


def query_cortex_search(
    config: AppConfig,
    query_text: str,
    *,
    filters: SearchFilters,
    limit: int,
    search_field: str = "description",
    mode: str = "Hybrid",
    rerank: bool = True,
    exclude_claim_id: str | None = None,
) -> CortexSearchResult:
    config.validate_cortex_search()
    query = clean_text(query_text)
    if not query:
        raise ValueError("Cortex Search query cannot be blank")
    if search_field not in CORTEX_SEARCH_FIELDS:
        raise ValueError(f"Unknown Cortex search field: {search_field}")
    if not 1 <= limit <= 1000:
        raise ValueError("Cortex Search limit must be between 1 and 1000")

    session = create_snowflake_session()
    root = create_cortex_root(session)
    service = (
        root.databases[config.cortex_search.database]
        .schemas[config.cortex_search.schema]
        .cortex_search_services[config.cortex_search.service]
    )
    response = service.search(
        multi_index_query={getattr(config.columns, search_field): [{"text": query}]},
        columns=cortex_return_columns(config.columns),
        filter=build_cortex_filter(
            filters,
            config.columns,
            exclude_claim_id=exclude_claim_id,
        ),
        scoring_config=build_cortex_scoring_config(
            mode,
            rerank=rerank,
        ),
        limit=limit,
    )
    return CortexSearchResult(
        frame=cortex_results_to_frame(response.results, config.columns),
        request_id=clean_text(response.request_id),
    )


def cortex_results_to_frame(
    results: list[dict[str, Any]],
    columns: ColumnConfig,
) -> pd.DataFrame:
    field_by_source = {
        _column_key(source): field
        for field, source in (
            ("claim_id", columns.claim_id),
            ("description", columns.description),
            ("damaged_object", columns.damaged_object),
            ("cause_of_loss", columns.cause_of_loss),
        )
    }
    for _, field, _ in _optional_column_fields():
        source = getattr(columns, field)
        if source:
            field_by_source[_column_key(source)] = field

    rows = []
    for rank, source_row in enumerate(results, start=1):
        row = {
            field_by_source.get(_column_key(key), _column_key(key)): value
            for key, value in source_row.items()
            if _column_key(key) != "@scores"
        }
        scores = _casefold_mapping(source_row.get("@scores") or source_row.get("@SCORES") or {})
        row["claim_id"] = clean_text(row.get("claim_id"))
        row["description"] = clean_text(row.get("description"))
        row["cortex_rank"] = rank
        for source_name, target_name in (
            ("cosine_similarity", "cortex_cosine_similarity"),
            ("text_match", "cortex_text_match"),
            ("reranker_score", "cortex_reranker_score"),
        ):
            if source_name in scores:
                row[target_name] = scores[source_name]
        rows.append(row)
    return pd.DataFrame(rows)


def build_cortex_facets_query(config: AppConfig) -> str:
    config.validate_cortex_search()
    expressions = []
    for field in CORTEX_CATEGORICAL_FIELDS:
        source = getattr(config.columns, field)
        if source:
            expression = source_identifier(source)
            expressions.append(
                f"ARRAY_AGG(DISTINCT {expression}) WITHIN GROUP (ORDER BY {expression}) "
                f"AS {quote_identifier(f'{field}_values')}"
            )

    if config.columns.loss_date:
        loss_year = f"YEAR({source_identifier(config.columns.loss_date)})"
        expressions.extend(
            [
                f"MIN({loss_year}) AS {quote_identifier('loss_year_min')}",
                f"MAX({loss_year}) AS {quote_identifier('loss_year_max')}",
            ]
        )
    for field in ("reserve_amount", "paid_amount"):
        source = getattr(config.columns, field)
        if source:
            expression = source_identifier(source)
            expressions.extend(
                [
                    f"MIN({expression}) AS {quote_identifier(f'{field}_min')}",
                    f"MAX({expression}) AS {quote_identifier(f'{field}_max')}",
                ]
            )

    selected = ", ".join(expressions) if expressions else f"COUNT(*) AS {quote_identifier('claim_count')}"
    return (
        f"SELECT {selected} FROM {source_identifier(config.snowflake_table)} "
        f"WHERE {searchable_text_predicate(config.columns)}"
    )


def load_cortex_facets(config: AppConfig) -> CortexFacets:
    session = create_snowflake_session()
    frame = session.sql(build_cortex_facets_query(config)).to_pandas()
    if frame.empty:
        return CortexFacets(options={}, ranges={})

    row = {clean_text(key).casefold(): value for key, value in frame.iloc[0].items()}
    options = {
        field: _facet_values(row.get(f"{field}_values"))
        for field in CORTEX_CATEGORICAL_FIELDS
        if f"{field}_values" in row
    }
    ranges = {
        field: _facet_range(row.get(f"{field}_min"), row.get(f"{field}_max"), integer=field == "loss_year")
        for field in CORTEX_RANGE_FIELDS
        if f"{field}_min" in row and f"{field}_max" in row
    }
    return CortexFacets(options=options, ranges=ranges)


def load_source_claim_search_text(config: AppConfig, claim_id: str) -> str | None:
    config.validate_cortex_search()
    normalized_id = clean_text(claim_id)
    if not normalized_id:
        raise ValueError("Claim ID cannot be blank")
    claim_column = source_identifier(config.columns.claim_id)
    search_columns = {
        "description": config.columns.description,
        "damaged_object": config.columns.damaged_object,
        "cause_of_loss": config.columns.cause_of_loss,
    }
    selected = ", ".join(
        f"TO_VARCHAR({source_identifier(source)}) AS {quote_identifier(field)}"
        for field, source in search_columns.items()
    )
    query = (
        f"SELECT {selected} "
        f"FROM {source_identifier(config.snowflake_table)} "
        f"WHERE TO_VARCHAR({claim_column}) = ? LIMIT 2"
    )
    session = create_snowflake_session()
    frame = session.sql(query, params=[normalized_id]).to_pandas()
    if frame.empty:
        return None
    if len(frame) > 1:
        raise ValueError(f"Claim ID '{normalized_id}' is not unique in the Snowflake source table")
    row = {clean_text(key).casefold(): value for key, value in frame.iloc[0].items()}
    return "\n".join(
        text
        for field in CORTEX_SEARCH_FIELDS
        if (text := clean_text(row.get(field)))
    ) or None


def searchable_text_predicate(columns: ColumnConfig) -> str:
    sources = [columns.description, columns.damaged_object, columns.cause_of_loss]
    return "(" + " OR ".join(
        f"({source_identifier(source)} IS NOT NULL AND "
        f"TRIM(TO_VARCHAR({source_identifier(source)})) <> '')"
        for source in sources
    ) + ")"


def create_snowflake_session() -> Any:
    import streamlit as st

    return st.connection("snowflake").session()


def create_cortex_root(session: Any) -> Any:
    from snowflake.core import Root

    return Root(session)


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("\x00", " ")
    return WHITESPACE_RE.sub(" ", text).strip()


def source_identifier(identifier: str) -> str:
    if identifier.startswith('"') and identifier.endswith('"'):
        return identifier
    if SAFE_IDENTIFIER_RE.match(identifier):
        return identifier
    return quote_identifier(identifier)


def _column_key(identifier: Any) -> str:
    value = clean_text(identifier)
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1].replace('""', '"')
    return value.casefold()


def _optional_column_fields() -> list[tuple[str, str, bool]]:
    return [
        ("Line of business", "line_of_business", False),
        ("Claim type", "claim_type", False),
        ("Cause of loss", "cause_of_loss", False),
        ("Damaged object", "damaged_object", False),
        ("Country", "country", False),
        ("Claim status", "claim_status", False),
        ("Loss date", "loss_date", False),
        ("Reserve amount", "reserve_amount", False),
        ("Paid amount", "paid_amount", False),
        ("Currency", "currency", False),
        ("Policy type", "policy_type", False),
    ]


def _casefold_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {clean_text(key).casefold(): item for key, item in value.items()}


def _facet_values(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({clean_text(item) for item in value if clean_text(item)})


def _facet_range(
    minimum: Any,
    maximum: Any,
    *,
    integer: bool,
) -> tuple[float | int | None, float | int | None]:
    if pd.isna(minimum) or pd.isna(maximum):
        return (None, None)
    if integer:
        return (int(minimum), int(maximum))
    return (float(minimum), float(maximum))
