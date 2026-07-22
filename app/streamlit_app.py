from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.diagnostics_page import render_diagnostics_page
from app.index_setup_page import render_index_setup_page
from app.pattern_page import render_pattern_page
from app.search_page import (
    render_cortex_search_page,
    render_local_search_page,
    render_model_selector,
    render_retrieval_mode,
)
from app.ui_helpers import (
    app_header_html,
    inject_css,
    load_claims_frame,
    local_data_version,
    page_intro_html,
)
from src.chroma_store import get_existing_collection
from src.config import AppConfig, ModelConfig
from src.diagnostics import read_json
from src.indexing import manifest_collection_name


PAGES = [
    "Index Setup",
    "Similar Claims Search",
    "Claims Pattern Explorer",
    "Data & Embedding Diagnostics",
]
PAGE_LABELS = {
    "Index Setup": "Index Setup",
    "Similar Claims Search": "Similar Claims",
    "Claims Pattern Explorer": "Pattern Explorer",
    "Data & Embedding Diagnostics": "Diagnostics",
}
PAGE_TITLES = {
    "Index Setup": "Build and manage the claim index",
    "Similar Claims Search": "Find similar claims",
    "Claims Pattern Explorer": "Claims pattern map",
    "Data & Embedding Diagnostics": "Inspect data and embedding quality",
}
PAGE_SUBTITLES = {
    "Index Setup": "Load claims, create local embeddings, and manage the active Chroma index.",
    "Similar Claims Search": "Search indexed claims by meaning, keywords, or managed Cortex retrieval.",
    "Claims Pattern Explorer": "Explore recurring loss patterns and inspect the claims behind them.",
    "Data & Embedding Diagnostics": "Review index health, source quality, and local model diagnostics.",
}

st.set_page_config(
    page_title="Claims Similarity Explorer",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main(config: AppConfig | None = None) -> None:
    config = config or AppConfig.from_app_config()
    inject_css()

    st.markdown(app_header_html(index_is_ready(config)), unsafe_allow_html=True)
    page = st.radio(
        "Page",
        PAGES,
        horizontal=True,
        label_visibility="collapsed",
        format_func=PAGE_LABELS.get,
        key="page_navigation",
    )
    st.markdown(
        page_intro_html(PAGE_TITLES[page], PAGE_SUBTITLES[page]),
        unsafe_allow_html=True,
    )

    if page == "Index Setup":
        render_index_setup_page(config)
        return

    if page == "Similar Claims Search":
        retrieval_mode = render_retrieval_mode(config)
        if retrieval_mode == "Snowflake Cortex":
            render_cortex_search_page(config)
            return
        selected_model = render_model_selector(
            config,
            heading=None,
            key="model_selector_Similar Claims Search",
        )
        if selected_model is None:
            return
        _, collection, claims_frame, manifest, _, _ = load_model_context(config, selected_model)
        render_local_search_page(
            selected_model,
            collection,
            claims_frame,
            manifest,
            retrieval_mode=retrieval_mode,
        )
        return

    if page == "Claims Pattern Explorer":
        with st.sidebar:
            st.header("Explorer settings")
            selected_model = render_model_selector(
                config,
                heading=None,
                key=f"model_selector_{page}",
            )
    else:
        selected_model = render_model_selector(
            config,
            heading=None,
            key=f"model_selector_{page}",
        )
    if selected_model is None:
        return

    collection_name, collection, claims_frame, manifest, patterns, pattern_map = (
        load_model_context(config, selected_model)
    )
    if page == "Claims Pattern Explorer":
        render_pattern_page(
            config,
            selected_model,
            collection,
            claims_frame,
            manifest,
            patterns,
            pattern_map,
        )
    elif collection is None or claims_frame.empty:
        st.info("Open Index Setup and build an index before viewing diagnostics.")
    else:
        render_diagnostics_page(
            config,
            selected_model,
            collection_name,
            collection,
            claims_frame,
            manifest,
            patterns,
        )


def load_model_context(
    config: AppConfig,
    selected_model: ModelConfig,
) -> tuple[str, Any, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = read_json(config.index_manifest_path_for_model(selected_model.key))
    collection_name = manifest_collection_name(manifest) or ""
    if not collection_name:
        return "", None, pd.DataFrame(), manifest, {}, {}

    collection = get_existing_collection(config.chroma_dir, collection_name)
    if collection is None:
        return collection_name, None, pd.DataFrame(), manifest, {}, {}

    claims_frame = load_claims_frame(
        str(config.chroma_dir),
        collection_name,
        local_data_version(config, selected_model.key),
    )
    patterns, pattern_map = read_pattern_artifacts(
        config,
        selected_model.key,
        manifest,
    )
    return collection_name, collection, claims_frame, manifest, patterns, pattern_map


def index_is_ready(config: AppConfig) -> bool:
    for manifest_path in config.artifacts_dir.glob("index_manifest_*.json"):
        manifest = read_json(manifest_path)
        if manifest_collection_name(manifest) and int(manifest.get("record_count", 0) or 0) > 0:
            return True
    return False


def read_pattern_artifacts(
    config: AppConfig,
    model_key: str,
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    patterns = read_json(config.clusters_path_for_model(model_key))
    pattern_map = read_json(config.cluster_map_path_for_model(model_key))
    index_hash = manifest.get("index_hash")
    if not index_hash:
        return {}, {}
    if patterns.get("index_hash") != index_hash:
        patterns = {}
    if pattern_map.get("index_hash") != index_hash:
        pattern_map = {}
    return patterns, pattern_map


if __name__ == "__main__":
    main()
