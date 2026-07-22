# Claims Search

Python + Streamlit app for searching insurance claims with local semantic, BM25, and hybrid retrieval or optional Snowflake Cortex Search.

Local search uses Snowflake for ingestion and then reads claim documents, embeddings, and metadata from persistent ChromaDB. The optional Cortex Search mode queries a configured Snowflake Cortex Search service directly and does not require a local index.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The public repository includes the smallest local embedding model and the local reranker:

```text
models/embeddings/multilingual-e5-small/
models/rerankers/mmarco-mMiniLMv2-L12-H384-v1/
```

The app scans `models/embeddings/` and `models/rerankers/` at startup. Add another local model folder there and it appears in Streamlit without changing code. Model scanning does not load weights; weights are loaded only for indexing, search, or reranking. The app expects local Sentence Transformers models and does not call an external embedding or reranking API at runtime.

## Run the Local Demo

The repository includes a 100-row dummy claims table at `data/dummy_claims.csv`, with varied descriptions, causes of loss, lines of business, currencies, countries, and claim severities. Build a completely local Chroma index and run a sample semantic search with:

```powershell
python -m scripts.run_local_demo
```

This path reads the CSV directly and does not create a Snowflake session or require Snowflake credentials. Demo indexes and manifests are written under the ignored `.demo/` directory so they cannot replace the normal app data.

To browse the dummy index in Streamlit, run:

```powershell
python -m streamlit run app/local_demo_app.py
```

## Snowflake Connection

The app connects with Snowpark using Snowflake's native local connection files. It does not read Snowflake credentials from the repo.

On Windows, keep credentials in:

```toml
# C:\Users\<username>\AppData\Local\Snowflake\connections.toml
[myconnection]
account = "myorganization-myaccount"
user = "jdoe"
password = "..."
warehouse = "COMPUTE_WH"
database = "CLAIMS"
schema = "CLAIMS_META"
role = "..."
```

Set the default connection in the Snowflake config file:

```toml
# C:\Users\<username>\AppData\Local\Snowflake\config.toml
default_connection_name = "myconnection"
```

Snowpark creates sessions with:

```python
Session.builder.create()
```

The table and column mapping live in the tracked repo file `app_config.toml`:

```toml
[snowflake]
table = "SCHADEN"
row_limit = 1000

[cortex_search]
enabled = false
database = ""
schema = ""
service = ""

[columns]
claim_id = "claim_id"
description = "claim_description"
line_of_business = "line_of_business"
claim_type = "claim_type"
cause_of_loss = "cause_of_loss"
damaged_object = "damaged_object"
country = "country"
claim_status = "claim_status"
loss_date = "loss_date"
reserve_amount = "reserve_amount"
paid_amount = "paid_amount"
currency = "currency"
policy_type = "policy_type"
```

`claim_id` and `description` are required for local indexing. Cortex Search additionally requires `damaged_object` and `cause_of_loss`. Other optional metadata mappings can be empty to skip selecting, filtering, and rendering those fields. `row_limit` is optional; when set, local test indexing uses `SAMPLE (N ROWS)` to load a random Snowflake subset instead of the full table.

## Snowflake Cortex Search

Cortex Search is disabled by default. When enabled, `Snowflake Cortex` becomes the default search backend and `Local test` remains available separately. The Search field dropdown targets claim description, damaged object, or cause of loss through its text and vector indexes without loading a local embedding model or Chroma collection.

The Cortex UI provides Keyword, Semantic, and Hybrid modes and an on/off control for Snowflake's managed reranker. The defaults are Hybrid with reranking on.

The setup walkthrough is in [`notebooks/cortex_search_setup.ipynb`](notebooks/cortex_search_setup.ipynb). It covers:

- Creator and application-role grants.
- An optional dedicated X-Small refresh warehouse.
- Text and vector indexes for claim description, damaged object, and cause of loss.
- Canonical result columns, filterable attributes, and a text primary key.
- Explicit Cortex service creation and validation with `SEARCH_PREVIEW`.
- Low-latency application queries with `snowflake.core.Root`.
- Component scores, request IDs, owner-rights security, and ongoing service cost.

The notebook uses `CREATE OR REPLACE`, which temporarily makes the old service unavailable while Snowflake builds the new index. Review the generated SQL and required privileges before explicitly enabling the creation cell; service creation and refresh incur Snowflake cost. After the notebook recreates and validates the service, enable it in `app_config.toml`:

```toml
[cortex_search]
enabled = true
database = "CLAIMS"
schema = "CLAIMS_META"
service = "CLAIMS_SIMILARITY_SEARCH"
```

The application uses the same default local Snowflake connection profile as ingestion. The application role needs `USAGE` on the service database, schema, and Cortex Search service. It also needs `SELECT` on the configured source table because the independent Cortex UI loads filter facets and resolves typed claim IDs directly from Snowflake. Cortex searches the full service contents and ignores the local `snowflake.row_limit` ingestion setting.

If Cortex configuration, facets, claim lookup, or search fails, the page shows the Snowflake error and does not fall back to local retrieval.

## Build the Local Index

```powershell
python -m scripts.build_chroma_index
```

This loads Snowflake rows, hashes the prepared records and selected model folder, then reuses an existing matching Chroma collection or builds a new versioned collection:

- Loads selected columns from Snowflake through Snowpark Python, using `snowflake.row_limit` when configured.
- Cleans claim text.
- Builds embedding text from claim description, damaged object, and cause of loss only.
- Embeds with `models/embeddings/multilingual-e5-small/` by default.
- Persists records to `chroma_db/`.
- Writes the active per-model manifest, for example `artifacts/index_manifest_multilingual_e5_small.json`.

To build the index with another local embedding model, place it under `models/embeddings/` and pass the folder name:

```powershell
python -m scripts.build_chroma_index --model-key multilingual-e5-base
python -m scripts.build_chroma_index --model-key multilingual-e5-large
```

Search uses the active manifest for the selected embedding model. If the same Snowflake rows and model fingerprint are indexed again, embedding is skipped and the existing Chroma collection is reused.

The same indexing flow is available in Streamlit on the `Index Setup` tab. Indexing only runs after clicking `Load or refresh index`; the app does not rebuild Chroma on startup.

## Run the App

```powershell
python -m streamlit run app/streamlit_app.py
```

Pages:

- Claims Search
- Index Setup
- Data & Embedding Diagnostics

Claims Search is the default page. When configured, Snowflake Cortex is the default backend with field selection, Keyword, Semantic, Hybrid, and managed-reranker controls. The Local test backend retains semantic, BM25, hybrid, and local cross-encoder options. Index Setup manages the local test index, and Diagnostics includes a smoke-test button for the active local model.

## Tests

```powershell
pytest
```

## Notes

- Claims are searchable when at least one of claim description, damaged object, or cause of loss contains text.
- Claim ID, handler-like fields, payment amounts, reserve amounts, and statuses are metadata, not embedding text.
- BM25 and cross-encoder reranking are local experiment options for comparing search setups.
- Cross-encoder reranking may be slower on CPU.
