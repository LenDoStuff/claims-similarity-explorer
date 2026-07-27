from __future__ import annotations

import pytest

from src.config import AppConfig, ColumnConfig, CortexSearchConfig


def test_column_config_allows_blank_optional_mappings() -> None:
    columns = ColumnConfig.from_mapping(
        {
            "claim_id": "ID",
            "description": "TEXT",
            "damaged_object": "OBJECT",
            "cause_of_loss": "CAUSE",
            "line_of_business": "",
            "claim_type": "",
        }
    )

    columns.validate_required()
    assert columns.line_of_business == ""
    assert columns.claim_type == ""
    assert columns.country == ""


def test_column_config_does_not_invent_missing_required_mappings() -> None:
    columns = ColumnConfig.from_mapping({"claim_id": "ID"})

    with pytest.raises(
        ValueError,
        match="columns.description, columns.cause_of_loss, columns.damaged_object",
    ):
        columns.validate_required()


def test_app_config_reads_snowflake_service_and_columns(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "app_config.toml"
    config_path.write_text(
        """
[snowflake]
table = "CLAIMS"

[cortex_search]
database = "CLAIMS_DB"
schema = "SEARCH"
service = "CLAIMS_SERVICE"

[columns]
claim_id = "ID"
description = "TEXT"
damaged_object = "OBJECT"
cause_of_loss = "CAUSE"
line_of_business = ""
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr("src.config.DEFAULT_APP_CONFIG_PATH", config_path)

    config = AppConfig.from_app_config()

    assert config.snowflake_table == "CLAIMS"
    assert config.columns.claim_id == "ID"
    assert config.columns.line_of_business == ""
    assert config.cortex_search == CortexSearchConfig(
        database="CLAIMS_DB",
        schema="SEARCH",
        service="CLAIMS_SERVICE",
    )


@pytest.mark.parametrize(
    ("columns", "missing"),
    [
        (ColumnConfig(claim_id=""), "columns.claim_id"),
        (ColumnConfig(description=""), "columns.description"),
        (ColumnConfig(damaged_object=""), "columns.damaged_object"),
        (ColumnConfig(cause_of_loss=""), "columns.cause_of_loss"),
    ],
)
def test_column_config_rejects_blank_required_mappings(columns, missing) -> None:
    with pytest.raises(ValueError, match=missing):
        columns.validate_required()


def test_app_config_requires_table() -> None:
    config = AppConfig(
        cortex_search=CortexSearchConfig(
            database="CLAIMS_DB",
            schema="SEARCH",
            service="CLAIMS_SERVICE",
        )
    )

    with pytest.raises(ValueError, match="snowflake.table"):
        config.validate_cortex_search()


def test_cortex_config_requires_all_service_identifiers() -> None:
    with pytest.raises(
        ValueError,
        match="cortex_search.database, cortex_search.schema, cortex_search.service",
    ):
        CortexSearchConfig().validate()


def test_app_config_rejects_non_table_sections(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "app_config.toml"
    config_path.write_text(
        'snowflake = "CLAIMS"\ncolumns = "claim_description"',
        encoding="utf-8",
    )
    monkeypatch.setattr("src.config.DEFAULT_APP_CONFIG_PATH", config_path)

    with pytest.raises(ValueError, match="must be tables"):
        AppConfig.from_app_config()
