from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    AppConfig,
    DEFAULT_DUMMY_DATA_PATH,
    ModelConfig,
    discover_embedding_models,
    discover_reranker_models,
)
from src.diagnostics import read_json
from src.indexing import build_index_from_frame, build_index_from_snowflake, manifest_collection_name


def render_index_setup_page(config: AppConfig) -> None:
    st.caption("Load claims once, embed them with a local model, and save the index in Chroma.")

    embedding_models = discover_embedding_models()
    reranker_models = discover_reranker_models()
    render_model_tables(embedding_models, reranker_models)
    render_column_mapping(config)

    source = st.radio(
        "Index source",
        ["Local dummy claims", "Snowflake table"],
        horizontal=True,
        help="Use the local fixture for a no-Snowflake demo, or load the configured Snowflake table.",
    )
    source_error = None
    if source == "Local dummy claims":
        try:
            dummy_count = len(pd.read_csv(DEFAULT_DUMMY_DATA_PATH))
        except Exception as exc:
            source_error = exc
            st.error(f"Local dummy claims could not be read: {exc}")
        else:
            st.success(f"Local dummy claims configured: `{dummy_count}` rows from `{DEFAULT_DUMMY_DATA_PATH}`")
            st.caption("This source is fully local and does not create a Snowflake session.")
    else:
        try:
            config.validate_source()
        except ValueError as exc:
            st.warning(str(exc))
            source_error = exc
        else:
            st.success(f"Snowflake table configured in `app_config.toml`: `{config.snowflake_table}`")
            if config.snowflake_row_limit:
                st.caption(f"Indexing uses a random Snowflake sample of `{config.snowflake_row_limit}` rows.")
            else:
                st.caption("Indexing loads all rows from the configured Snowflake table.")
            st.caption("Snowpark uses the default local Snowflake connection from `connections.toml`.")

    if not embedding_models:
        st.info("Add local embedding models under `models/embeddings` before indexing.")
        return

    model_by_key = {model.key: model for model in embedding_models}
    default_index = next(
        (index for index, model in enumerate(embedding_models) if model.key == config.model_key),
        0,
    )
    selected_key = st.selectbox(
        "Embedding model to index",
        options=[model.key for model in embedding_models],
        index=default_index,
        format_func=lambda key: model_by_key[key].label,
    )
    selected_model = model_by_key[selected_key]
    manifest = read_json(config.index_manifest_path_for_model(selected_model.key))
    render_active_index_summary(manifest)

    clicked = st.button(
        "Load or refresh index",
        type="primary",
        disabled=source_error is not None,
        use_container_width=True,
    )
    if not clicked:
        return

    with st.spinner("Loading claims and preparing the Chroma index..."):
        try:
            if source == "Local dummy claims":
                frame = pd.read_csv(DEFAULT_DUMMY_DATA_PATH)
                result = build_index_from_frame(
                    config,
                    selected_model,
                    frame,
                    source="local_csv",
                    source_identity=str(DEFAULT_DUMMY_DATA_PATH.resolve()),
                )
            else:
                result = build_index_from_snowflake(config, selected_model)
        except Exception as exc:
            st.error(f"Index build failed: {exc}")
            return

    if result.status == "current":
        st.success("Index is current. Existing Chroma collection was reused.")
    elif result.status == "activated_existing":
        st.success("Matching Chroma collection already exists and is now active.")
    else:
        st.success("Index built and saved in Chroma.")
    render_active_index_summary(result.manifest)


def render_model_tables(
    embedding_models: list[ModelConfig],
    reranker_models: list[ModelConfig],
) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("**Embedding models**")
        st.table(model_rows(embedding_models))
    with right:
        st.markdown("**Rerank models**")
        st.table(model_rows(reranker_models))


def render_column_mapping(config: AppConfig) -> None:
    st.markdown("**Snowflake column mapping**")
    st.caption("Mappings are read from `app_config.toml`; credentials stay in your local Snowflake files.")
    st.table(pd.DataFrame(config.columns.mapping_rows()))


def model_rows(models: list[ModelConfig]) -> pd.DataFrame:
    rows = [
        {
            "key": model.key,
            "label": model.label,
            "local_path": str(model.model_dir),
        }
        for model in models
    ]
    return pd.DataFrame(rows or [{"key": "", "label": "No models found", "local_path": ""}])


def render_active_index_summary(manifest: dict[str, Any]) -> None:
    if not manifest_collection_name(manifest):
        st.info("No active hash-based index manifest exists for this embedding model yet.")
        return
    st.json(
        {
            "collection_name": manifest.get("collection_name"),
            "record_count": manifest.get("record_count"),
            "index_hash": manifest.get("index_hash"),
            "dataset_hash": manifest.get("dataset_hash"),
            "model_fingerprint": manifest.get("model_fingerprint"),
            "refreshed_at_utc": manifest.get("refreshed_at_utc"),
            "refresh_strategy": manifest.get("refresh_strategy"),
        }
    )
