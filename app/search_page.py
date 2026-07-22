from __future__ import annotations

from html import escape
from textwrap import dedent
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    AppConfig,
    ModelConfig,
    discover_embedding_models,
    discover_reranker_models,
)
from src.cortex_search import (
    CORTEX_CATEGORICAL_FIELDS,
    CortexFacets,
    load_cortex_facets,
    load_source_claim_description,
    query_cortex_search,
)
from src.similarity_search import (
    SearchFilters,
    apply_rerank_scores,
    merge_search_candidates,
    query_bm25_candidates,
    query_similar_claims,
)
from src.text_preprocessing import clean_text


def render_model_selector(
    config: AppConfig,
    *,
    heading: str | None,
    key: str,
) -> ModelConfig | None:
    if heading:
        st.subheader(heading)
    models = discover_embedding_models()
    if not models:
        st.warning("No local embedding models were found in `models/embeddings`.")
        return None

    models_by_key = {model.key: model for model in models}
    default_index = next(
        (index for index, model in enumerate(models) if model.key == config.model_key),
        0,
    )
    selected_key = st.selectbox(
        "Embedding model",
        options=list(models_by_key),
        index=default_index,
        format_func=lambda key: models_by_key[key].label,
        key=key,
    )
    return models_by_key[selected_key]


def render_retrieval_mode(config: AppConfig) -> str:
    st.subheader("Search Configuration")
    modes = ["Semantic", "BM25", "Hybrid"]
    if config.cortex_search.enabled:
        modes.append("Snowflake Cortex")
    return st.selectbox("Retrieval mode", modes)


def render_local_search_page(
    selected_model: ModelConfig,
    collection: Any,
    claims_frame: pd.DataFrame,
    manifest: dict[str, Any],
    *,
    retrieval_mode: str,
) -> None:
    if claims_frame.empty:
        if manifest.get("collection_name") and manifest.get("index_hash"):
            st.info(
                f"The active Chroma collection for {selected_model.label} is missing or has no claims. "
                "Open Index Setup and click `Load or refresh index`."
            )
        else:
            st.info(
                f"No active Chroma index is available for {selected_model.label}. "
                "Open Index Setup and click `Load or refresh index`."
            )
        return

    filters = render_filters(claims_frame)
    top_n, semantic_weight, candidate_pool, reranker_model, rerank_top_k = (
        render_local_search_controls(retrieval_mode)
    )

    st.subheader("Search")
    st.caption(f"Using `{selected_model.key}` from `{manifest.get('collection_name', '')}`.")
    query_source = st.radio("Query source", ["Free text", "Existing claim"], horizontal=True)
    query_text = ""
    selected_claim = None
    if query_source == "Free text":
        query_text = st.text_area("Free-text claim description", height=130)
    else:
        selected_claim = existing_claim_selector(claims_frame)

    if not st.button("Search", type="primary", use_container_width=True):
        st.info("Enter a claim description or select an existing claim, then run search.")
        return

    source_claim_id = None
    search_text = clean_text(query_text)
    if query_source == "Existing claim" and selected_claim:
        source_row = claims_frame[claims_frame["claim_id"] == selected_claim].head(1)
        if not source_row.empty:
            source_claim_id = selected_claim
            search_text = clean_text(source_row.iloc[0].get("document"))

    if not search_text:
        st.warning("Provide free text." if query_source == "Free text" else "Select an existing claim.")
        return

    try:
        semantic_results = pd.DataFrame()
        if retrieval_mode in {"Semantic", "Hybrid"}:
            from src.embeddings import load_embedding_model

            model = load_embedding_model(str(selected_model.model_dir))
            query_embedding = model.encode_queries([search_text])
            semantic_results = query_similar_claims(
                collection,
                query_embedding,
                filters=filters,
                top_n=candidate_pool,
                candidate_multiplier=1,
                exclude_claim_id=source_claim_id,
            )

        bm25_results = pd.DataFrame()
        if retrieval_mode in {"BM25", "Hybrid"}:
            bm25_results = query_bm25_candidates(
                claims_frame,
                search_text,
                filters=filters,
                candidate_pool=candidate_pool,
                exclude_claim_id=source_claim_id,
            )

        results = merge_search_candidates(
            semantic_results,
            bm25_results,
            retrieval_mode=retrieval_mode,
            semantic_weight=semantic_weight,
        )
        if reranker_model is not None and not results.empty:
            from src.embeddings import load_reranker_model

            rerank_candidates = results.head(rerank_top_k)
            reranker = load_reranker_model(str(reranker_model.model_dir))
            rerank_scores = reranker.predict(
                search_text,
                rerank_candidates["document"].fillna("").astype(str).tolist(),
            )
            results = apply_rerank_scores(rerank_candidates, rerank_scores)
    except Exception as exc:
        st.error(f"Search failed: {exc}")
        return

    results = results.head(top_n)
    if results.empty:
        st.warning("No matching claims found for the selected filters.")
        return
    render_result_cards(results, search_text, filters)


def render_cortex_search_page(config: AppConfig) -> None:
    try:
        config.validate_cortex_search()
        facets = load_cached_cortex_facets(config)
    except Exception as exc:
        st.error(f"Cortex Search configuration failed: {exc}")
        return

    filters = render_cortex_filters(facets)
    top_n = st.slider("Top results", min_value=5, max_value=50, value=10, step=5)

    st.subheader("Search")
    service_name = ".".join(
        [
            config.cortex_search.database,
            config.cortex_search.schema,
            config.cortex_search.service,
        ]
    )
    st.caption(f"Using Snowflake Cortex Search service `{service_name}`.")
    query_source = st.radio("Query source", ["Free text", "Existing claim ID"], horizontal=True)
    query_text = ""
    source_claim_id = None
    if query_source == "Free text":
        query_text = st.text_area("Free-text claim description", height=130)
    else:
        source_claim_id = st.text_input("Existing claim ID")

    if not st.button("Search", type="primary", use_container_width=True):
        st.info("Enter a claim description or claim ID, then run search.")
        return

    try:
        if query_source == "Existing claim ID":
            if not clean_text(source_claim_id):
                st.warning("Provide a claim ID.")
                return
            query_text = load_source_claim_description(config, source_claim_id)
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
                exclude_claim_id=source_claim_id,
            )
    except Exception as exc:
        st.error(f"Cortex Search failed: {exc}")
        return

    if response.frame.empty:
        st.warning("No matching claims found for the selected filters.")
        return
    render_result_cards(
        response.frame,
        query_text,
        filters,
        backend="Snowflake Cortex",
        request_id=response.request_id,
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_cortex_facets(config: AppConfig) -> CortexFacets:
    return load_cortex_facets(config)


def render_local_search_controls(
    retrieval_mode: str,
) -> tuple[int, float, int, ModelConfig | None, int]:
    reranker_models = discover_reranker_models()
    reranker_by_key = {model.key: model for model in reranker_models}
    rerank, results = st.columns(2)
    with rerank:
        rerank_options = ["Off", *reranker_by_key]
        rerank_mode = st.selectbox(
            "Rerank model",
            rerank_options,
            format_func=lambda key: "Off" if key == "Off" else reranker_by_key[key].label,
        )
    with results:
        top_n = st.slider("Top results", min_value=5, max_value=50, value=10, step=5)

    left, middle, right = st.columns(3)
    with left:
        candidate_pool = st.slider("Candidate pool", min_value=50, max_value=300, value=100, step=25)
    with middle:
        semantic_weight = 1.0
        if retrieval_mode == "Hybrid":
            semantic_weight = st.slider("Semantic weight", 0.0, 1.0, 0.7, 0.05)
    with right:
        rerank_top_k = min(50, candidate_pool)
        if rerank_mode != "Off":
            rerank_top_k = st.slider(
                "Rerank top-K",
                min_value=top_n,
                max_value=candidate_pool,
                value=min(max(50, top_n), candidate_pool),
                step=5,
            )

    reranker_model = None if rerank_mode == "Off" else reranker_by_key[rerank_mode]
    return top_n, semantic_weight, candidate_pool, reranker_model, rerank_top_k


def render_result_cards(
    results: pd.DataFrame,
    query_text: str,
    filters: SearchFilters,
    *,
    backend: str = "Local",
    request_id: str = "",
) -> None:
    inject_result_card_css()
    filter_count = active_filter_count(filters)
    st.markdown(
        f"""
        <div class="claim-results-header">
            <div>
                <h2>Results</h2>
                <p>Showing the most similar claims to your query.</p>
            </div>
            <div class="claim-results-toolbar">
                <div class="claim-query-box">{escape(query_text)}</div>
                <div class="claim-toolbar-pill">Backend: {escape(backend)}</div>
                <div class="claim-toolbar-pill">Filters <span>{filter_count}</span></div>
                <div class="claim-toolbar-pill">Sort by: Match score</div>
            </div>
            <div class="claim-result-count">{len(results)} results found</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        st.markdown(result_card_html(rank, row), unsafe_allow_html=True)
    if request_id:
        st.caption(f"Snowflake request ID: `{request_id}`")


def result_card_html(rank: int, row: pd.Series) -> str:
    claim_id = escape(clean_text(row.get("claim_id")))
    description = escape(result_description(row))
    cortex_result = clean_text(row.get("search_backend")) == "Snowflake Cortex"
    if cortex_result:
        score_block = """
            <div class="claim-score-block claim-cortex-score-block">
                <div class="claim-score-label">Managed retrieval</div>
                <div class="claim-cortex-score">Snowflake Cortex</div>
            </div>
        """
    else:
        score = score_float(row.get("final_score", row.get("similarity", 0)))
        score_text = format_score(score)
        score_percent = max(0.0, min(score, 1.0)) * 100
        score_block = f"""
            <div class="claim-score-block">
                <div class="claim-score-label">Match score</div>
                <div class="claim-score-row">
                    <span>{score_text}</span>
                    <div class="claim-score-track"><div style="width: {score_percent:.0f}%"></div></div>
                </div>
            </div>
        """
    # Keep the nested score markup on one line. Streamlit's Markdown parser
    # treats indented lines inside a block as a code fence otherwise.
    score_block = " ".join(dedent(score_block).split())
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
    items = result_score_items(row)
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
        '</div>'
    )


def inject_result_card_css() -> None:
    st.markdown(
        """
        <style>
        .claim-results-header {
            margin-top: 1.2rem;
            margin-bottom: 1rem;
        }
        .claim-results-header h2 {
            margin: 0 0 0.2rem 0;
            font-size: 1.7rem;
        }
        .claim-results-header p,
        .claim-result-count {
            color: #64748b;
            margin: 0;
            font-size: 0.9rem;
        }
        .claim-results-toolbar {
            display: grid;
            grid-template-columns: minmax(260px, 1fr) auto auto;
            gap: 1rem;
            align-items: center;
            margin: 1.25rem 0 0.75rem;
        }
        .claim-query-box,
        .claim-toolbar-pill {
            border: 1px solid #dfe7f1;
            border-radius: 8px;
            background: #ffffff;
            min-height: 42px;
            display: flex;
            align-items: center;
            color: #26364d;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .claim-query-box {
            padding: 0 1rem;
        }
        .claim-toolbar-pill {
            padding: 0 1rem;
            gap: 0.6rem;
            white-space: nowrap;
            font-size: 0.9rem;
        }
        .claim-toolbar-pill span {
            display: inline-flex;
            min-width: 22px;
            min-height: 22px;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            background: #dcfce7;
            color: #15803d;
            font-size: 0.8rem;
            font-weight: 700;
        }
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
        .claim-score-block {
            min-width: 310px;
        }
        .claim-score-label {
            color: #64748b;
            font-size: 0.78rem;
            margin-bottom: 0.25rem;
        }
        .claim-score-row {
            display: grid;
            grid-template-columns: 58px 1fr;
            gap: 0.75rem;
            align-items: center;
        }
        .claim-score-row span {
            color: #16a34a;
            font-size: 1.05rem;
            font-weight: 800;
        }
        .claim-cortex-score {
            color: #0369a1;
            font-size: 1.05rem;
            font-weight: 800;
            padding: 0.35rem 0;
        }
        .claim-score-track {
            height: 8px;
            background: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
        }
        .claim-score-track div {
            height: 100%;
            background: #16a34a;
            border-radius: inherit;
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
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .claim-chip span {
            color: #64748b;
            margin-right: 0.3rem;
        }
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
        .claim-tile:last-child {
            border-right: none;
        }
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
            .claim-results-toolbar,
            .claim-tile-row,
            .claim-score-details {
                grid-template-columns: 1fr;
            }
            .claim-card-top {
                flex-direction: column;
            }
            .claim-score-block {
                min-width: 100%;
            }
            .claim-tile {
                border-right: none;
                border-bottom: 1px solid #dfe7f1;
            }
            .claim-tile:last-child {
                border-bottom: none;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def result_description(row: pd.Series) -> str:
    document = clean_text(row.get("document"))
    prefix = "Claim description:"
    if not document.casefold().startswith(prefix.casefold()):
        return document
    description = document[len(prefix):].strip()
    marker_index = description.casefold().find(" line of business:")
    return description[:marker_index].strip() if marker_index >= 0 else description


def result_score_items(row: pd.Series) -> list[tuple[str, str]]:
    items = []
    if "cortex_cosine_similarity" in row and pd.notna(row.get("cortex_cosine_similarity")):
        items.append(("Cortex cosine similarity", format_score(row.get("cortex_cosine_similarity"))))
    if "cortex_text_match" in row and pd.notna(row.get("cortex_text_match")):
        items.append(("Cortex text match", format_score(row.get("cortex_text_match"))))
    if "cortex_reranker_score" in row and pd.notna(row.get("cortex_reranker_score")):
        items.append(("Cortex reranker", format_score(row.get("cortex_reranker_score"))))
    semantic_value = row.get("semantic_score")
    similarity_value = row.get("similarity")
    if positive_score(semantic_value):
        items.append(("Semantic similarity", format_score(semantic_value)))
    elif positive_score(similarity_value):
        items.append(("Semantic similarity", format_score(similarity_value)))
    if positive_score(row.get("bm25_score")):
        items.append(("BM25 normalized", format_score(row.get("bm25_score"))))
    if "rerank_score" in row and pd.notna(row.get("rerank_score")):
        items.append(("Rerank", format_score(row.get("rerank_score"))))
    if "distance" in row and pd.notna(row.get("distance")):
        items.append(("Chroma distance", format_score(row.get("distance"))))
    return items


def positive_score(value: Any) -> bool:
    return (number := numeric_value(value)) is not None and number > 0


def active_filter_count(filters: SearchFilters) -> int:
    return len(filters.equality) + sum(
        bounds != (None, None)
        for bounds in [
            filters.loss_year_range,
            filters.reserve_amount_range,
            filters.paid_amount_range,
        ]
    )


def format_score(value: Any) -> str:
    return f"{score_float(value):.3f}"


def score_float(value: Any) -> float:
    return numeric_value(value) or 0.0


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


def existing_claim_selector(frame: pd.DataFrame) -> str | None:
    claim_id_by_label = {}
    for _, row in frame.sort_values("claim_id").iterrows():
        claim_id = clean_text(row.get("claim_id"))
        summary = " | ".join(
            value
            for field in ["line_of_business", "claim_type", "country", "claim_status"]
            if (value := clean_text(row.get(field)))
        )
        label = f"{claim_id} - {summary}" if summary else claim_id
        claim_id_by_label[label] = claim_id
    selected_label = st.selectbox("Existing claim", ["", *claim_id_by_label])
    return claim_id_by_label.get(selected_label)


def render_filters(frame: pd.DataFrame) -> SearchFilters:
    with st.sidebar:
        st.header("Filters")
        equality = {}
        for field in ["line_of_business", "claim_type", "cause_of_loss", "country", "claim_status", "policy_type"]:
            if field not in frame:
                continue
            options = [
                "All",
                *sorted(clean_text(value) for value in frame[field].dropna().unique() if clean_text(value)),
            ]
            value = st.selectbox(field.replace("_", " ").title(), options)
            if value != "All":
                equality[field] = value

        loss_year_range = numeric_range(frame, "loss_year", "Loss year", integer=True)
        reserve_range = numeric_range(frame, "reserve_amount", "Reserve amount")
        paid_range = numeric_range(frame, "paid_amount", "Paid amount")

    return SearchFilters(
        equality=equality,
        loss_year_range=loss_year_range,
        reserve_amount_range=reserve_range,
        paid_amount_range=paid_range,
    )


def render_cortex_filters(facets: CortexFacets) -> SearchFilters:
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


def numeric_range(
    frame: pd.DataFrame,
    column: str,
    label: str,
    *,
    integer: bool = False,
) -> tuple[int | float | None, int | float | None]:
    if column not in frame:
        return (None, None)
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return (None, None)
    low = int(values.min()) if integer else float(values.min())
    high = int(values.max()) if integer else float(values.max())
    if low == high:
        return (None, None)
    selected = st.slider(label, min_value=low, max_value=high, value=(low, high))
    return (None, None) if selected == (low, high) else selected
