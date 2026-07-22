from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.chroma_store import reset_collection
from src.clustering import PATTERN_ARTIFACT_SCHEMA_VERSION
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


def test_streamlit_model_dropdown_and_missing_index_message(tmp_path) -> None:
    config = make_app_config(tmp_path)

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    page_selector = next(radio for radio in app.radio if radio.label == "Page")
    assert page_selector.options == [
        "Index Setup",
        "Similar Claims",
        "Pattern Explorer",
        "Diagnostics",
    ]
    assert page_selector.value == "Index Setup"
    rendered_html = "\n".join(markdown.value for markdown in app.markdown)
    assert "app-shell-header" in rendered_html
    assert "Claims Similarity Explorer" in rendered_html
    assert "Build and manage the claim index" in rendered_html
    assert "Index needed" in rendered_html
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
        metadatas=[{"claim_id": "1", "country": "DE", "description_length": 43}],
        embeddings=[[1.0, 0.0]],
    )
    write_manifest(config, collection_name, record_count=1, index_hash="active-test")

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value(
        "Similar Claims Search"
    )
    app.run(timeout=60)

    assert not app.exception
    assert any(subheader.value == "Search Configuration" for subheader in app.subheader)
    assert any(select.label == "Embedding model" for select in app.selectbox)
    retrieval_select = next(select for select in app.selectbox if select.label == "Retrieval mode")
    assert "Snowflake Cortex" not in retrieval_select.options
    rerank_select = next(select for select in app.selectbox if select.label == "Rerank model")
    assert "Off" in rerank_select.options
    assert any("mmarco" in option.lower() for option in rerank_select.options)
    assert any(slider.label == "Candidate pool" for slider in app.slider)
    query_source = next(radio for radio in app.radio if radio.label == "Query source")
    assert query_source.options == ["Free text", "Existing claim"]

    retrieval_select.set_value("BM25")
    next(area for area in app.text_area if area.label == "Free-text claim description").set_value(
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
            options={"country": ["DE", "FR"], "claim_type": ["Water Damage"]},
            ranges={"loss_year": (2023, 2025), "reserve_amount": (1000.0, 5000.0)},
        ),
    )
    monkeypatch.setattr(
        "app.search_page.query_cortex_search",
        lambda *_args, **_kwargs: CortexSearchResult(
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
        ),
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value(
        "Similar Claims Search"
    )
    app.run(timeout=60)
    retrieval = next(select for select in app.selectbox if select.label == "Retrieval mode")
    assert "Snowflake Cortex" in retrieval.options
    retrieval.set_value("Snowflake Cortex")
    app.run(timeout=60)

    assert not app.exception
    assert not any(select.label == "Embedding model" for select in app.selectbox)
    assert not any(select.label == "Rerank model" for select in app.selectbox)
    assert any(slider.label == "Top results" for slider in app.slider)
    assert any(select.label == "Country" for select in app.selectbox)

    next(area for area in app.text_area if area.label == "Free-text claim description").set_value(
        "warehouse water leak"
    )
    next(button for button in app.button if button.label == "Search").click()
    app.run(timeout=60)

    assert not app.exception
    assert any("Snowflake Cortex" in markdown.value for markdown in app.markdown)
    assert any("Cortex cosine similarity" in markdown.value for markdown in app.markdown)
    assert any("request-123" in caption.value for caption in app.caption)


def test_cortex_mode_surfaces_configuration_error(tmp_path) -> None:
    config = replace(
        make_app_config(tmp_path),
        cortex_search=CortexSearchConfig(enabled=True),
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value(
        "Similar Claims Search"
    )
    app.run(timeout=60)
    next(select for select in app.selectbox if select.label == "Retrieval mode").set_value(
        "Snowflake Cortex"
    )
    app.run(timeout=60)

    assert not app.exception
    assert any("cortex_search.database" in error.value for error in app.error)


def test_pattern_artifacts_are_validated_independently(tmp_path) -> None:
    from app.streamlit_app import read_pattern_artifacts

    config = make_app_config(tmp_path)
    config.clusters_path_for_model("model").parent.mkdir(parents=True, exist_ok=True)
    config.clusters_path_for_model("model").write_text(
        json.dumps({"index_hash": "stale", "scopes": [{"scope_id": "portfolio"}]}),
        encoding="utf-8",
    )
    config.cluster_map_path_for_model("model").write_text(
        json.dumps({"index_hash": "current", "points": [{"claim_id": "1"}]}),
        encoding="utf-8",
    )

    patterns, pattern_map = read_pattern_artifacts(
        config,
        "model",
        {"index_hash": "current"},
    )

    assert patterns == {}
    assert pattern_map["points"] == [{"claim_id": "1"}]


def test_pattern_explorer_builds_the_selected_setup_on_demand(tmp_path) -> None:
    config = make_app_config(tmp_path)
    collection_name = "claims_pattern_auto_test"
    collection = reset_collection(config.chroma_dir, collection_name)
    records = pattern_records()
    collection.upsert(
        ids=[record["claim_id"] for record in records],
        documents=[record["document"] for record in records],
        metadatas=[record["metadata"] for record in records],
        embeddings=[record["embedding"] for record in records],
    )
    write_manifest(config, collection_name, record_count=len(records), index_hash="pattern-auto")

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value(
        "Claims Pattern Explorer"
    )
    app.run(timeout=60)

    assert not app.exception
    assert not config.clusters_path_for_model("multilingual-e5-small").exists()
    assert any("pattern-setup-heading" in markdown.value for markdown in app.markdown)
    assert any(select.label == "Scope" for select in app.selectbox)
    assert any(select.label == "Resolution" for select in app.selectbox)
    text_fields = next(item for item in app.multiselect if item.label == "Text fields")
    assert text_fields.value == ["Claim description", "Damaged object", "Cause of loss"]
    balance = next(slider for slider in app.slider if slider.label == "Semantic versus keyword weight")
    assert balance.value == 70
    assert {
        "Claim description weight",
        "Damaged object weight",
        "Cause of loss weight",
    }.issubset({item.label for item in app.number_input})
    text_fields.set_value(["Claim description", "Cause of loss"])
    balance.set_value(40)
    app.run(timeout=60)
    next(
        item for item in app.number_input if item.label == "Claim description weight"
    ).set_value(75)
    next(
        item for item in app.number_input if item.label == "Cause of loss weight"
    ).set_value(25)
    next(button for button in app.button if button.label == "Analyze patterns").click()
    app.run(timeout=90)

    assert not app.exception
    assert config.clusters_path_for_model("multilingual-e5-small").exists()
    saved = json.loads(
        config.clusters_path_for_model("multilingual-e5-small").read_text(encoding="utf-8")
    )
    assert saved["analysis_config"]["text_fields"] == [
        "claim_description",
        "cause_of_loss",
    ]
    assert saved["analysis_config"]["field_weights"] == {
        "claim_description": 0.75,
        "cause_of_loss": 0.25,
    }
    assert saved["analysis_config"]["semantic_weight"] == 0.4
    assert saved["analysis_config"]["keyword_weight"] == pytest.approx(0.6)
    assert not any(slider.label == "Number of clusters" for slider in app.slider)
    assert not any(radio.label == "Explorer section" for radio in app.radio)
    assert any("Claims pattern map" in markdown.value for markdown in app.markdown)


def test_pattern_explorer_renders_portfolio_pattern_library(tmp_path) -> None:
    config = make_app_config(tmp_path)
    collection_name = "claims_pattern_sections_test"
    collection = reset_collection(config.chroma_dir, collection_name)
    records = pattern_records()
    write_current_pattern_fixture(config, collection, collection_name, records)

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)
    next(radio for radio in app.radio if radio.label == "Page").set_value(
        "Claims Pattern Explorer"
    )
    app.run(timeout=60)

    assert not app.exception
    assert not any(radio.label == "Perspective" for radio in app.radio)
    assert any("pattern-metric-grid" in markdown.value for markdown in app.markdown)
    assert any(button.label == "Analyze patterns" for button in app.button)
    assert next(select for select in app.selectbox if select.label == "Scope").value == "All indexed claims"
    assert next(select for select in app.selectbox if select.label == "Resolution").value == "balanced"
    assert not any(slider.label == "Number of clusters" for slider in app.slider)
    assert not any(radio.label == "Explorer section" for radio in app.radio)
    assert any(select.label == "Selected pattern" for select in app.selectbox)
    assert any(control.label == "Display" for control in app.segmented_control)
    assert app.get("plotly_chart")
    assert any("pattern-card" in markdown.value for markdown in app.markdown)
    assert any("pattern-side-panel" in markdown.value for markdown in app.markdown)
    fire_card = next(
        button for button in app.button if button.label == "Select and highlight Fire losses"
    )
    fire_card.click()
    app.run(timeout=60)
    selected_pattern = next(select for select in app.selectbox if select.label == "Selected pattern")
    assert selected_pattern.value == "portfolio::P2"
    assert any("pattern-financial-list" in markdown.value for markdown in app.markdown)
    assert any("Claims in selected pattern" in markdown.value for markdown in app.markdown)
    rendered_text = "\n".join(markdown.value for markdown in app.markdown)
    assert "Representative claims" not in rendered_text
    assert "Borderline members" not in rendered_text
    assert "Distinctive attributes" not in rendered_text
    assert "Financials by currency" in rendered_text

    next(select for select in app.selectbox if select.label == "Scope").set_value(
        "One line of business"
    )
    app.run(timeout=60)
    assert not app.exception
    assert any(select.label == "Line of business" for select in app.selectbox)
    assert any("No current result exists for this configuration" in info.value for info in app.info)

def write_current_pattern_fixture(config, collection, collection_name, records) -> None:
    build_id = "pattern-build-test"
    index_hash = "pattern-sections"
    pattern_ids = ["portfolio::P1"] * 4 + ["portfolio::P2"] * 4
    metadatas = []
    for record, pattern_id in zip(records, pattern_ids):
        metadatas.append(
            {
                **record["metadata"],
                "pattern_build_id": build_id,
                "portfolio_pattern_id": pattern_id,
                "portfolio_pattern_status": "assigned",
                "portfolio_membership_strength": 0.9,
                "portfolio_anomaly_score": 0.1,
            }
        )
    collection.upsert(
        ids=[record["claim_id"] for record in records],
        documents=[record["document"] for record in records],
        metadatas=metadatas,
        embeddings=[record["embedding"] for record in records],
    )
    write_manifest(config, collection_name, record_count=len(records), index_hash=index_hash)
    patterns = {
        "schema_version": PATTERN_ARTIFACT_SCHEMA_VERSION,
        "build_id": build_id,
        "index_hash": index_hash,
        "created_at_utc": "2026-07-19T00:00:00+00:00",
        "algorithm": "HDBSCAN",
        "resolution": "balanced",
        "analysis_config": {
            "scope_type": "portfolio",
            "scope_value": None,
            "resolution": "balanced",
            "min_cluster_size": None,
            "min_samples": None,
            "text_fields": ["claim_description", "damaged_object", "cause_of_loss"],
            "field_weights": {
                "claim_description": 0.6,
                "damaged_object": 0.2,
                "cause_of_loss": 0.2,
            },
            "semantic_weight": 0.7,
            "keyword_weight": 0.3,
        },
        "source_record_count": len(records),
        "record_count": len(records),
        "features": {
            "text_fields": ["claim_description", "damaged_object", "cause_of_loss"],
            "field_weights": {
                "claim_description": 0.6,
                "damaged_object": 0.2,
                "cause_of_loss": 0.2,
            },
            "semantic_weight": 0.7,
            "keyword_weight": 0.3,
            "semantic_source": "fresh_field_embeddings",
            "keyword_representation": "word_tfidf_1_2_grams_svd_64",
        },
        "scopes": [
            {
                "scope_id": "portfolio",
                "scope_type": "portfolio",
                "status": "ready",
                "record_count": 8,
                "parameters": {"min_cluster_size": 3, "min_samples": 2},
                "metrics": {
                    "pattern_count": 2,
                    "coverage": 1.0,
                    "noise_count": 0,
                    "silhouette_score": 0.8,
                    "mean_membership_strength": 0.9,
                },
                "patterns": [
                    pattern_payload("portfolio::P1", "Water leakage", records[0:4]),
                    pattern_payload("portfolio::P2", "Fire losses", records[4:8]),
                ],
            },
        ],
    }
    points = []
    for index, (record, pattern_id) in enumerate(zip(records, pattern_ids)):
        points.append(
            {
                "claim_id": record["claim_id"],
                "x": float(index),
                "y": float(index % 2),
                "description": record["document"],
                "portfolio_pattern_id": pattern_id,
                "portfolio_pattern_status": "assigned",
                "portfolio_membership_strength": 0.9,
                "portfolio_anomaly_score": 0.1,
            }
        )
    pattern_map = {
        "schema_version": PATTERN_ARTIFACT_SCHEMA_VERSION,
        "build_id": build_id,
        "index_hash": index_hash,
        "resolution": "balanced",
        "analysis_config": patterns["analysis_config"],
        "projection": {
            "method": "UMAP",
            "metric": "euclidean",
            "feature_space": "weighted_text_semantic_keyword_hybrid",
        },
        "points": points,
    }
    config.clusters_path_for_model("multilingual-e5-small").parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    config.clusters_path_for_model("multilingual-e5-small").write_text(
        json.dumps(patterns),
        encoding="utf-8",
    )
    config.cluster_map_path_for_model("multilingual-e5-small").write_text(
        json.dumps(pattern_map),
        encoding="utf-8",
    )


def pattern_payload(pattern_id, label, records) -> dict:
    return {
        "pattern_id": pattern_id,
        "medoid_claim_id": records[0]["claim_id"],
        "label": label,
        "size": len(records),
        "distinctive_terms": label.lower().split(),
        "attribute_lift": [
            {"field": "damaged_object", "value": label, "lift": 2.0, "share": 1.0}
        ],
        "explanation": f"Grouped by distinctive {label.lower()} descriptions.",
        "mean_membership_strength": 0.9,
        "representative_claims": [
            {
                "claim_id": records[0]["claim_id"],
                "description": records[0]["document"],
                "membership_strength": 0.95,
                "anomaly_score": 0.05,
            }
        ],
        "borderline_claims": [
            {
                "claim_id": records[-1]["claim_id"],
                "description": records[-1]["document"],
                "membership_strength": 0.7,
                "anomaly_score": 0.3,
            }
        ],
        "common_metadata": {},
        "currency_financials": [],
    }


def pattern_records() -> list[dict]:
    records = []
    for index in range(4):
        records.append(
            {
                "claim_id": f"W-{index}",
                "document": (
                    f"Claim description: Water pipe leakage damaged warehouse stock {index}\n"
                    "Line of business: Property\nClaim type: Water Damage\n"
                    "Cause of loss: Pipe Leakage\nDamaged object: Warehouse\nCountry: DE"
                ),
                "metadata": {
                    "line_of_business": "Property",
                    "claim_type": "Water Damage",
                    "cause_of_loss": "Pipe Leakage",
                    "damaged_object": "Warehouse",
                    "country": "DE",
                    "claim_status": "Open",
                    "loss_date": f"2024-0{index + 1}-10",
                    "loss_year": 2024,
                    "reserve_amount": 1000.0 + index,
                    "paid_amount": 100.0,
                    "currency": "EUR",
                },
                "embedding": [1.0, index * 0.01],
            }
        )
    for index in range(4):
        records.append(
            {
                "claim_id": f"F-{index}",
                "document": (
                    f"Claim description: Electrical fire damaged production machinery {index}\n"
                    "Line of business: Property\nClaim type: Fire\n"
                    "Cause of loss: Electrical Fault\nDamaged object: Machinery\nCountry: DE"
                ),
                "metadata": {
                    "line_of_business": "Property",
                    "claim_type": "Fire",
                    "cause_of_loss": "Electrical Fault",
                    "damaged_object": "Machinery",
                    "country": "DE",
                    "claim_status": "Closed",
                    "loss_date": f"2024-0{index + 5}-10",
                    "loss_year": 2024,
                    "reserve_amount": 5000.0 + index,
                    "paid_amount": 1000.0,
                    "currency": "EUR",
                },
                "embedding": [index * 0.01, 1.0],
            }
        )
    return records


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
