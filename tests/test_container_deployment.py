from __future__ import annotations

import tomllib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_snowflake_manifest_uses_container_runtime_and_required_artifacts() -> None:
    manifest = (PROJECT_ROOT / "snowflake.yml").read_text(encoding="utf-8")

    assert "runtime_name: SYSTEM$ST_CONTAINER_RUNTIME_PY3_11" in manifest
    assert "main_file: app/streamlit_app.py" in manifest
    assert "STREAMLIT_QUERY_WAREHOUSE: CLAIMS_APP_WH" in manifest
    assert "STREAMLIT_COMPUTE_POOL: STREAMLIT_COMPUTE_POOL" in manifest
    assert "STREAMLIT_PYPI_EAI: PYPI_ACCESS_INTEGRATION" in manifest
    for artifact in (
        "app/*.py",
        "src/*.py",
        ".streamlit/config.toml",
        "app_config.toml",
        "pyproject.toml",
    ):
        assert artifact in manifest


def test_container_dependencies_match_runtime_requirements() -> None:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    assert project["requires-python"] == ">=3.11"
    assert "streamlit>=1.50" in project["dependencies"]
    assert "snowflake>=1.6" in project["dependencies"]
