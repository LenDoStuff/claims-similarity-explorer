from __future__ import annotations

from html import escape
from textwrap import dedent
from typing import Any

import pandas as pd
import streamlit as st

from src.config import AppConfig
from src.cortex_search import (
    CORTEX_CATEGORICAL_FIELDS,
    CORTEX_SEARCH_MODES,
    SEARCH_FIELD_LABELS,
    CortexFacets,
    SearchFilters,
    clean_text,
    load_cortex_facets,
    load_source_claim_search_text,
    query_cortex_search,
)


def render_search_field_selector() -> str:
    selected_label = st.selectbox("Search field", list(SEARCH_FIELD_LABELS.values()))
    return next(field for field, label in SEARCH_FIELD_LABELS.items() if label == selected_label)


def render_search_page(config: AppConfig, search_field: str) -> None:
    try:
        config.validate_cortex_search()
        facets = load_cached_cortex_facets(config)
    except Exception as exc:
        st.error(f"Cortex Search configuration failed: {exc}")
        return

    mode, rerank, top_n = render_search_controls()
    filters = render_filters(facets)

    st.subheader("Search")
    service_name = ".".join(
        [
            config.cortex_search.database,
            config.cortex_search.schema,
            config.cortex_search.service,
        ]
    )
    st.caption(
        f"Using Snowflake Cortex Search service `{service_name}` on "
        f"{SEARCH_FIELD_LABELS[search_field].lower()}."
    )
    query_source = st.radio("Query source", ["Free text", "Existing claim ID"], horizontal=True)
    query_text = ""
    source_claim_id = None
    if query_source == "Free text":
        query_text = st.text_area("Claim search text", height=130)
    else:
        source_claim_id = st.text_input("Existing claim ID")

    if not st.button("Search", type="primary", width="stretch"):
        st.info("Enter search text or a claim ID, then run search.")
        return

    try:
        if query_source == "Existing claim ID":
            if not clean_text(source_claim_id):
                st.warning("Provide a claim ID.")
                return
            query_text = load_source_claim_search_text(config, source_claim_id)
            if not query_text:
                st.warning(f"Claim ID `{clean_text(source_claim_id)}` was not found.")
                return
        elif not clean_text(query_text):
            st.warning("Provide free text.")
            return

        with st.spinner("Searching Snowflake Cortex..."):
            response = query_cortex_search(
                config,
                query_text,
                filters=filters,
                limit=top_n,
                search_field=search_field,
                mode=mode,
                rerank=rerank,
                exclude_claim_id=source_claim_id,
            )
    except Exception as exc:
        st.error(f"Cortex Search failed: {exc}")
        return

    if response.frame.empty:
        st.warning("No matching claims found for the selected filters.")
        return
    render_result_cards(response.frame, request_id=response.request_id)


def render_search_controls() -> tuple[str, bool, int]:
    mode_col, rerank_col, results_col = st.columns(3)
    with mode_col:
        mode = st.selectbox(
            "Search mode",
            CORTEX_SEARCH_MODES,
            index=CORTEX_SEARCH_MODES.index("Hybrid"),
        )
    with rerank_col:
        rerank = st.toggle("Managed reranker", value=True)
    with results_col:
        top_n = st.slider("Top results", min_value=5, max_value=50, value=10, step=5)
    return mode, rerank, top_n


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_cortex_facets(config: AppConfig) -> CortexFacets:
    return load_cortex_facets(config)


def render_filters(facets: CortexFacets) -> SearchFilters:
    with st.sidebar:
        st.header("Filters")
        equality = {}
        for field in CORTEX_CATEGORICAL_FIELDS:
            options = facets.options.get(field, [])
            if not options:
                continue
            value = st.selectbox(field.replace("_", " ").title(), ["All", *options])
            if value != "All":
                equality[field] = value

        loss_year_range = facet_numeric_range(facets, "loss_year", "Loss year", integer=True)
        reserve_range = facet_numeric_range(facets, "reserve_amount", "Reserve amount")
        paid_range = facet_numeric_range(facets, "paid_amount", "Paid amount")

    return SearchFilters(
        equality=equality,
        loss_year_range=loss_year_range,
        reserve_amount_range=reserve_range,
        paid_amount_range=paid_range,
    )


def facet_numeric_range(
    facets: CortexFacets,
    field: str,
    label: str,
    *,
    integer: bool = False,
) -> tuple[int | float | None, int | float | None]:
    low, high = facets.ranges.get(field, (None, None))
    if low is None or high is None or low == high:
        return (None, None)
    if integer:
        low, high = int(low), int(high)
    else:
        low, high = float(low), float(high)
    selected = st.slider(label, min_value=low, max_value=high, value=(low, high))
    return (None, None) if selected == (low, high) else selected


def render_result_cards(results: pd.DataFrame, *, request_id: str = "") -> None:
    inject_result_card_css()
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        st.markdown(result_card_html(rank, row), unsafe_allow_html=True)
    if request_id:
        st.caption(f"Snowflake request ID: `{request_id}`")


def result_card_html(rank: int, row: pd.Series) -> str:
    claim_id = escape(clean_text(row.get("claim_id")))
    description = escape(result_description(row))
    score_block = " ".join(
        dedent(
            """
            <div class="claim-score-block">
                <div class="claim-score-label">Managed retrieval</div>
                <div class="claim-cortex-score">Snowflake Cortex</div>
            </div>
            """
        ).split()
    )
    chips = "".join(
        result_chip_html(row, field, label, status=(field == "claim_status"))
        for label, field in [
            ("Line", "line_of_business"),
            ("Type", "claim_type"),
            ("Cause", "cause_of_loss"),
            ("Object", "damaged_object"),
            ("Country", "country"),
            ("Status", "claim_status"),
        ]
    )
    tiles = "".join(
        result_tile_html(row, field, label)
        for label, field in [
            ("Reserve", "reserve_amount"),
            ("Paid", "paid_amount"),
            ("Loss date", "loss_date"),
            ("Policy", "policy_type"),
        ]
    )
    chips_html = f'<div class="claim-chip-row">{chips}</div>' if chips else ""
    tiles_html = f'<div class="claim-tile-row">{tiles}</div>' if tiles else ""
    scores_html = score_details_html(row)
    card_html = dedent(
        f"""
        <div class="claim-result-card">
        <div class="claim-card-top">
            <div class="claim-card-identity">
                <span class="claim-rank">#{rank}</span>
                <span class="claim-id">{claim_id}</span>
            </div>
        __SCORE_BLOCK__
        </div>
        <div class="claim-description">{description}</div>
        {chips_html}
        {tiles_html}
        {scores_html}
        </div>
        """
    ).strip()
    return card_html.replace("__SCORE_BLOCK__", score_block)


def result_chip_html(row: pd.Series, field: str, label: str, *, status: bool = False) -> str:
    if field not in row or pd.isna(row.get(field)):
        return ""
    value = escape(format_metadata_value(field, row.get(field)))
    class_name = "claim-chip claim-chip-status" if status else "claim-chip"
    return f'<span class="{class_name}"><span>{escape(label)}</span> {value}</span>'


def result_tile_html(row: pd.Series, field: str, label: str) -> str:
    if field not in row or pd.isna(row.get(field)):
        return ""
    if field in {"reserve_amount", "paid_amount"}:
        value = format_amount_html(row, field)
    else:
        value = escape(format_metadata_value(field, row.get(field)))
    return f'<div class="claim-tile"><span>{escape(label)}</span><strong>{value}</strong></div>'


def score_details_html(row: pd.Series) -> str:
    items = [
        (label, format_score(row.get(field)))
        for label, field in [
            ("Cortex cosine similarity", "cortex_cosine_similarity"),
            ("Cortex text match", "cortex_text_match"),
            ("Cortex reranker", "cortex_reranker_score"),
        ]
        if field in row and pd.notna(row.get(field))
    ]
    if not items:
        return ""
    cells = "".join(
        f'<div class="claim-score-detail"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in items
    )
    return (
        '<div class="claim-score-details">'
        '<div class="claim-score-title">Scoring details</div>'
        f'<div class="claim-score-detail-grid">{cells}</div>'
        "</div>"
    )


def result_description(row: pd.Series) -> str:
    description = clean_text(row.get("claim_description"))
    if description:
        return description
    return " | ".join(
        f"{label}: {value}"
        for label, field in (
            ("Cause of loss", "cause_of_loss"),
            ("Damaged object", "damaged_object"),
        )
        if (value := clean_text(row.get(field)))
    )


def format_score(value: Any) -> str:
    return f"{numeric_value(value) or 0.0:.3f}"


def numeric_value(value: Any) -> float | None:
    try:
        return None if pd.isna(value) else float(value)
    except (TypeError, ValueError):
        return None


def format_metadata_value(field: str, value: Any) -> str:
    number = numeric_value(value)
    if field in {"reserve_amount", "paid_amount"} and number is not None:
        return f"{number:,.0f}"
    if field == "loss_year" and number is not None:
        return str(int(number))
    return clean_text(value)


def format_amount_html(row: pd.Series, field: str) -> str:
    number = numeric_value(row.get(field))
    amount = f"{number:,.0f}" if number is not None else escape(clean_text(row.get(field)))
    currency = clean_text(row.get("currency"))
    symbols = {"EUR": "&euro;", "GBP": "&pound;", "USD": "$"}
    prefix = symbols.get(currency, f"{escape(currency)} " if currency else "")
    return f"{prefix}{amount}"


def inject_result_card_css() -> None:
    st.markdown(
        """
        <style>
        .claim-result-card {
            border: 1px solid #dfe7f1;
            border-radius: 8px;
            background: #ffffff;
            padding: 1.1rem 1.25rem 0.7rem;
            margin: 1rem 0;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
        }
        .claim-card-top {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: flex-start;
        }
        .claim-card-identity {
            display: flex;
            gap: 1rem;
            align-items: center;
        }
        .claim-rank {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 40px;
            height: 40px;
            border-radius: 8px;
            background: #dcfce7;
            color: #0f3d25;
            font-weight: 800;
            font-size: 1.05rem;
        }
        .claim-id {
            color: #039855;
            background: #f0fdf4;
            border-radius: 6px;
            padding: 0.35rem 0.55rem;
            font-family: monospace;
            font-weight: 800;
        }
        .claim-score-block {min-width: 210px}
        .claim-score-label {
            color: #64748b;
            font-size: 0.78rem;
            margin-bottom: 0.25rem;
        }
        .claim-cortex-score {
            color: #0369a1;
            font-size: 1.05rem;
            font-weight: 800;
            padding: 0.35rem 0;
        }
        .claim-description {
            margin: 1.1rem 0 0.75rem;
            color: #0f172a;
            font-size: 1.15rem;
            line-height: 1.45;
            font-weight: 750;
        }
        .claim-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.8rem;
        }
        .claim-chip {
            border: 1px solid #dfe7f1;
            border-radius: 6px;
            padding: 0.38rem 0.65rem;
            color: #334155;
            background: #ffffff;
            font-size: 0.82rem;
        }
        .claim-chip span {color: #64748b; margin-right: 0.3rem}
        .claim-chip-status {
            background: #f0fdf4;
            color: #15803d;
            border-color: #d7f5df;
        }
        .claim-tile-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            border: 1px solid #dfe7f1;
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 0.75rem;
        }
        .claim-tile {
            padding: 0.8rem 1rem;
            min-height: 62px;
            border-right: 1px solid #dfe7f1;
        }
        .claim-tile:last-child {border-right: none}
        .claim-tile span {
            display: block;
            color: #64748b;
            font-size: 0.75rem;
            margin-bottom: 0.25rem;
        }
        .claim-tile strong {
            color: #0f172a;
            font-size: 0.92rem;
            font-weight: 700;
        }
        .claim-score-details {
            border-top: 1px solid #e5e7eb;
            padding-top: 0.65rem;
            display: grid;
            grid-template-columns: 120px minmax(0, 1fr);
            gap: 0.75rem;
            align-items: start;
        }
        .claim-score-title {
            color: #334155;
            font-weight: 700;
            font-size: 0.82rem;
            padding-top: 0.45rem;
        }
        .claim-score-detail-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 0.5rem;
        }
        .claim-score-detail {
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            background: #f8fafc;
            padding: 0.45rem 0.6rem;
        }
        .claim-score-detail span {
            display: block;
            color: #64748b;
            font-size: 0.74rem;
            margin-bottom: 0.18rem;
        }
        .claim-score-detail strong {
            color: #0f172a;
            font-size: 0.88rem;
        }
        @media (max-width: 900px) {
            .claim-tile-row,
            .claim-score-details {grid-template-columns: 1fr}
            .claim-card-top {flex-direction: column}
            .claim-score-block {min-width: 100%}
            .claim-tile {border-right: none; border-bottom: 1px solid #dfe7f1}
            .claim-tile:last-child {border-bottom: none}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
