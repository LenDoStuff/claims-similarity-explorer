from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.chroma_store import reset_collection
from src.config import AppConfig, CortexSearchConfig
from src.cortex_search import CortexFacets, CortexSearchResult
from src.indexing import IndexBuildResult


def run_streamlit_app(config) -> None:
    from app.streamlit_app import main

    main(config)


def make_app_config(tmp_path) -> AppConfig:
    return AppConfig(
        snowflake_table="CLAIMS",
        snowflake_row_limit=10,
        chroma_dir=tmp_path / "chroma",
        artifacts_dir=tmp_path / "artifacts",
    )


def test_streamlit_defaults_to_claims_search_and_keeps_index_setup(tmp_path) -> None:
    config = make_app_config(tmp_path)

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    page_selector = next(radio for radio in app.radio if radio.label == "Page")
    assert page_selector.options == ["Claims Search", "Index Setup", "Diagnostics"]
    assert page_selector.value == "Claims Search"
    rendered_html = "\n".join(markdown.value for markdown in app.markdown)
    assert "app-shell-header" in rendered_html
    assert "Claims Search" in rendered_html
    assert "Find relevant claims" in rendered_html
    assert "Index needed" in rendered_html
    assert any("No active Chroma index" in message.value for message in app.info)
    backend = next(select for select in app.selectbox if select.label == "Search backend")
    assert backend.options == ["Local test"]
    search_field = next(select for select in app.selectbox if select.label == "Search field")
    assert search_field.options == ["Claim description", "Damaged object", "Cause of loss"]
    assert search_field.value == "Claim description"

    page_selector.set_value("Index Setup")
    app.run(timeout=60)

    assert not app.exception
    assert any("Snowflake column mapping" in markdown.value for markdown in app.markdown)
    source_select = next(radio for radio in app.radio if radio.label == "Index source")
    assert source_select.options == ["Local dummy claims", "Snowflake table"]
    assert source_select.value == "Local dummy claims"
    assert any("Local dummy claims configured" in message.value for message in app.success)
    model_select = next(select for select in app.selectbox if select.label == "Embedding model to index")
    assert "Multilingual E5 Small" in model_select.options
    assert model_select.value == "multilingual-e5-small"


def test_app_shell_reports_ready_index_from_manifest(tmp_path) -> None:
    from app.streamlit_app import index_is_ready

    config = make_app_config(tmp_path)
    write_manifest(config, "claims_ready", record_count=100, index_hash="ready-index")

    assert index_is_ready(config) is True


def test_streamlit_local_dummy_refresh_uses_expanded_fixture(monkeypatch, tmp_path) -> None:
    config = make_app_config(tmp_path)
    calls = {}

    def fake_build_index_from_frame(config_arg, model_arg, frame, **kwargs):
        calls["record_count"] = len(frame)
        calls["source"] = kwargs["source"]
        return IndexBuildResult(
            status="rebuilt",
            collection_name="claims_multilingual_e5_small_dummy",
            manifest_path=config_arg.index_manifest_path_for_model(model_arg.key),
            manifest={
                "collection_name": "claims_multilingual_e5_small_dummy",
                "record_count": len(frame),
                "index_hash": "dummy-index",
            },
        )

    monkeypatch.setattr("app.index_setup_page.build_index_from_frame", fake_build_index_from_frame)
    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value("Index Setup")
    app.run(timeout=60)

    next(button for button in app.button if button.label == "Load or refresh index").click()
    app.run(timeout=60)

    assert not app.exception
    assert calls == {"record_count": 100, "source": "local_csv"}
    assert any("Index built and saved in Chroma" in message.value for message in app.success)


def test_streamlit_search_configuration_controls_render(tmp_path) -> None:
    config = make_app_config(tmp_path)
    collection_name = "claims_multilingual_e5_small_active_test"
    collection = reset_collection(config.chroma_dir, collection_name)
    collection.upsert(
        ids=["1"],
        documents=["Claim description: water leakage in warehouse"],
        metadatas=[
            {
                "claim_id": "1",
                "country": "DE",
                "cause_of_loss": "Pipe leakage",
                "description_length": 43,
            }
        ],
        embeddings=[[1.0, 0.0]],
    )
    write_manifest(config, collection_name, record_count=1, index_hash="active-test")

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    assert any(subheader.value == "Search Configuration" for subheader in app.subheader)
    backend = next(select for select in app.selectbox if select.label == "Search backend")
    assert backend.options == ["Local test"]
    assert any(select.label == "Embedding model" for select in app.selectbox)
    retrieval_select = next(select for select in app.selectbox if select.label == "Retrieval mode")
    assert "Snowflake Cortex" not in retrieval_select.options
    rerank_select = next(select for select in app.selectbox if select.label == "Rerank model")
    assert "Off" in rerank_select.options
    assert any("mmarco" in option.lower() for option in rerank_select.options)
    assert any(slider.label == "Candidate pool" for slider in app.slider)
    assert not any(select.label.casefold() == "cause of loss" for select in app.selectbox)
    query_source = next(radio for radio in app.radio if radio.label == "Query source")
    assert query_source.options == ["Free text", "Existing claim"]

    retrieval_select.set_value("BM25")
    next(area for area in app.text_area if area.label == "Search text").set_value(
        "water leakage"
    )
    next(button for button in app.button if button.label == "Search").click()
    app.run(timeout=60)

    assert not app.exception
    assert any("claim-result-card" in markdown.value for markdown in app.markdown)


def test_cortex_mode_runs_without_local_model_or_chroma(monkeypatch, tmp_path) -> None:
    config = replace(
        make_app_config(tmp_path),
        cortex_search=CortexSearchConfig(
            enabled=True,
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )
    monkeypatch.setattr(
        "app.search_page.load_cached_cortex_facets",
        lambda _config: CortexFacets(
            options={
                "country": ["DE", "FR"],
                "claim_type": ["Water Damage"],
                "cause_of_loss": ["Burst pipe"],
            },
            ranges={"loss_year": (2023, 2025), "reserve_amount": (1000.0, 5000.0)},
        ),
    )
    calls = []
    monkeypatch.setattr(
        "app.search_page.query_cortex_search",
        lambda *_args, **kwargs: (
            calls.append(kwargs)
            or CortexSearchResult(
                frame=pd.DataFrame(
                    [
                        {
                            "claim_id": "C-2",
                            "document": "Pipe leakage damaged warehouse stock",
                            "country": "DE",
                            "claim_type": "Water Damage",
                            "cortex_rank": 1,
                            "search_backend": "Snowflake Cortex",
                            "cortex_cosine_similarity": 0.82,
                        }
                    ]
                ),
                request_id="request-123",
            )
        ),
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    backend = next(select for select in app.selectbox if select.label == "Search backend")
    assert backend.options == ["Snowflake Cortex", "Local test"]
    assert backend.value == "Snowflake Cortex"
    search_field = next(select for select in app.selectbox if select.label == "Search field")
    assert search_field.options == ["Claim description", "Damaged object", "Cause of loss"]
    search_field.set_value("Damaged object")
    app.run(timeout=60)
    assert not any(select.label == "Embedding model" for select in app.selectbox)
    assert not any(select.label == "Rerank model" for select in app.selectbox)
    mode = next(select for select in app.selectbox if select.label == "Search mode")
    assert mode.options == ["Keyword", "Semantic", "Hybrid"]
    assert mode.value == "Hybrid"
    reranker = next(toggle for toggle in app.toggle if toggle.label == "Managed reranker")
    assert reranker.value is True
    assert any(slider.label == "Top results" for slider in app.slider)
    assert any(select.label == "Country" for select in app.selectbox)
    assert not any(select.label.casefold() == "cause of loss" for select in app.selectbox)

    next(area for area in app.text_area if area.label == "Claim search text").set_value(
        "warehouse water leak"
    )
    next(button for button in app.button if button.label == "Search").click()
    app.run(timeout=60)

    assert not app.exception
    assert any("Snowflake Cortex" in markdown.value for markdown in app.markdown)
    assert any("Cortex cosine similarity" in markdown.value for markdown in app.markdown)
    assert any("request-123" in caption.value for caption in app.caption)
    assert len(calls) == 1
    assert calls[0]["limit"] == 10
    assert calls[0]["search_field"] == "damaged_object"
    assert calls[0]["mode"] == "Hybrid"
    assert calls[0]["rerank"] is True
    assert calls[0]["exclude_claim_id"] is None


def test_cortex_mode_surfaces_configuration_error(tmp_path) -> None:
    config = replace(
        make_app_config(tmp_path),
        cortex_search=CortexSearchConfig(enabled=True),
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    assert any("cortex_search.database" in error.value for error in app.error)


def test_cortex_backend_can_switch_to_local_test(monkeypatch, tmp_path) -> None:
    config = replace(
        make_app_config(tmp_path),
        cortex_search=CortexSearchConfig(
            enabled=True,
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )
    monkeypatch.setattr(
        "app.search_page.load_cached_cortex_facets",
        lambda _config: CortexFacets(options={}, ranges={}),
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(select for select in app.selectbox if select.label == "Search backend").set_value(
        "Local test"
    )
    app.run(timeout=60)

    assert not app.exception
    retrieval = next(select for select in app.selectbox if select.label == "Retrieval mode")
    assert retrieval.options == ["Semantic", "BM25", "Hybrid"]
    assert any(select.label == "Embedding model" for select in app.selectbox)


def write_manifest(config, collection_name, *, record_count, index_hash) -> None:
    path = config.index_manifest_path_for_model("multilingual-e5-small")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "collection_name": collection_name,
                "record_count": record_count,
                "index_hash": index_hash,
            }
        ),
        encoding="utf-8",
    )
