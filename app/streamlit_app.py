from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.diagnostics_page import render_diagnostics_page
from app.index_setup_page import render_index_setup_page
from app.search_page import (
    render_backend_selector,
    render_cortex_search_page,
    render_local_retrieval_mode,
    render_local_search_page,
    render_model_selector,
    render_search_field_selector,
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
    "Claims Search",
    "Index Setup",
    "Data & Embedding Diagnostics",
]
PAGE_LABELS = {
    "Claims Search": "Claims Search",
    "Index Setup": "Index Setup",
    "Data & Embedding Diagnostics": "Diagnostics",
}
PAGE_TITLES = {
    "Claims Search": "Find relevant claims",
    "Index Setup": "Build and manage the claim index",
    "Data & Embedding Diagnostics": "Inspect data and embedding quality",
}
PAGE_SUBTITLES = {
    "Claims Search": "Search indexed claims by meaning, keywords, or managed Cortex retrieval.",
    "Index Setup": "Load claims, create local embeddings, and manage the active Chroma index.",
    "Data & Embedding Diagnostics": "Review index health, source quality, and local model diagnostics.",
}

st.set_page_config(
    page_title="Claims Search",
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

    if page == "Claims Search":
        backend = render_backend_selector(config)
        search_field = render_search_field_selector()
        if backend == "Snowflake Cortex":
            render_cortex_search_page(config, search_field)
            return
        retrieval_mode = render_local_retrieval_mode()
        selected_model = render_model_selector(
            config,
            heading=None,
            key="model_selector_Claims Search",
        )
        if selected_model is None:
            return
        _, collection, claims_frame, manifest = load_model_context(config, selected_model)
        render_local_search_page(
            selected_model,
            collection,
            claims_frame,
            manifest,
            retrieval_mode=retrieval_mode,
            search_field=search_field,
        )
        return

    if page == "Index Setup":
        render_index_setup_page(config)
        return

    selected_model = render_model_selector(
        config,
        heading=None,
        key=f"model_selector_{page}",
    )
    if selected_model is None:
        return

    collection_name, collection, claims_frame, manifest = load_model_context(
        config, selected_model
    )
    if collection is None or claims_frame.empty:
        st.info("Open Index Setup and build an index before viewing diagnostics.")
    else:
        render_diagnostics_page(
            config,
            selected_model,
            collection_name,
            collection,
            claims_frame,
            manifest,
        )


def load_model_context(
    config: AppConfig,
    selected_model: ModelConfig,
) -> tuple[str, Any, pd.DataFrame, dict[str, Any]]:
    manifest = read_json(config.index_manifest_path_for_model(selected_model.key))
    collection_name = manifest_collection_name(manifest) or ""
    if not collection_name:
        return "", None, pd.DataFrame(), manifest

    collection = get_existing_collection(config.chroma_dir, collection_name)
    if collection is None:
        return collection_name, None, pd.DataFrame(), manifest

    claims_frame = load_claims_frame(
        str(config.chroma_dir),
        collection_name,
        local_data_version(config, selected_model.key),
    )
    return collection_name, collection, claims_frame, manifest


def index_is_ready(config: AppConfig) -> bool:
    for manifest_path in config.artifacts_dir.glob("index_manifest_*.json"):
        manifest = read_json(manifest_path)
        if manifest_collection_name(manifest) and int(manifest.get("record_count", 0) or 0) > 0:
            return True
    return False


if __name__ == "__main__":
    main()
