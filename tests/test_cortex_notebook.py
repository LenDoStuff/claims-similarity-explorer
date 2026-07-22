from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "cortex_search_setup.ipynb"


def test_cortex_setup_notebook_contains_setup_and_query_workflow() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    )

    assert notebook["nbformat"] == 4
    assert "CREATE OR REPLACE CORTEX SEARCH SERVICE" in source
    assert "PRIMARY KEY (claim_id)" in source
    assert "TEXT INDEXES claim_description, damaged_object, cause_of_loss" in source
    assert "VECTOR INDEXES" in source
    assert "claim_description (model=" in source
    assert "damaged_object (model=" in source
    assert "cause_of_loss (model=" in source
    assert "search_predicate" in source
    assert "'scoring_config'" in source
    assert "text_boosts" not in source
    assert "vector_boosts" not in source
    assert "SNOWFLAKE.CORTEX_EMBED_USER" in source
    assert "GRANT USAGE ON CORTEX SEARCH SERVICE" in source
    assert "SNOWFLAKE.CORTEX.SEARCH_PREVIEW" in source
    assert ".cortex_search_services[SERVICE_NAME]" in source
    assert "response.request_id" in source
    assert "[cortex_search]" in source
    assert "enabled = true" in source
