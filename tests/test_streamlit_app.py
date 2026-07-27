from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import AppConfig, ColumnConfig, CortexSearchConfig
from src.cortex_search import CortexFacets, CortexSearchResult


def run_streamlit_app(config) -> None:
    from app.streamlit_app import main

    main(config)


def make_app_config() -> AppConfig:
    return AppConfig(
        snowflake_table="CLAIMS",
        columns=ColumnConfig(
            claim_id="claim_id",
            description="claim_description",
            damaged_object="damaged_object",
            cause_of_loss="cause_of_loss",
        ),
        cortex_search=CortexSearchConfig(
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        ),
    )


def test_streamlit_renders_only_snowflake_cortex_search(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.search_page.load_cached_cortex_facets",
        lambda _config: CortexFacets(
            options={
                "country": ["DE", "FR"],
                "claim_type": ["Water Damage"],
            },
            ranges={"loss_year": (2023, 2025), "reserve_amount": (1000.0, 5000.0)},
        ),
    )

    app = AppTest.from_function(run_streamlit_app, args=(make_app_config(),))
    app.run(timeout=60)

    assert not app.exception
    rendered_html = "\n".join(markdown.value for markdown in app.markdown)
    assert "app-shell-header" in rendered_html
    assert "Snowflake Cortex" in rendered_html
    assert "Find relevant claims" in rendered_html
    assert not app.radio or all(radio.label != "Page" for radio in app.radio)
    assert not any(select.label == "Search backend" for select in app.selectbox)

    search_field = next(select for select in app.selectbox if select.label == "Search field")
    assert search_field.options == ["Claim description", "Damaged object", "Cause of loss"]
    mode = next(select for select in app.selectbox if select.label == "Search mode")
    assert mode.options == ["Keyword", "Semantic", "Hybrid"]
    assert mode.value == "Hybrid"
    assert next(toggle for toggle in app.toggle if toggle.label == "Managed reranker").value is True
    assert any(slider.label == "Top results" for slider in app.slider)
    assert any(select.label == "Country" for select in app.selectbox)


def test_streamlit_runs_cortex_search(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.search_page.load_cached_cortex_facets",
        lambda _config: CortexFacets(options={}, ranges={}),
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
                            "description": "Pipe leakage damaged warehouse stock",
                            "country": "DE",
                            "cortex_cosine_similarity": 0.82,
                        }
                    ]
                ),
                request_id="request-123",
            )
        ),
    )

    app = AppTest.from_function(run_streamlit_app, args=(make_app_config(),))
    app.run(timeout=60)
    next(select for select in app.selectbox if select.label == "Search field").set_value(
        "Damaged object"
    )
    app.run(timeout=60)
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


def test_streamlit_surfaces_configuration_error() -> None:
    config = AppConfig(
        snowflake_table="CLAIMS",
        columns=make_app_config().columns,
    )

    app = AppTest.from_function(run_streamlit_app, args=(config,))
    app.run(timeout=60)

    assert not app.exception
    assert any("cortex_search.database" in error.value for error in app.error)
