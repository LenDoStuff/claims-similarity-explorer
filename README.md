# Claims Similarity Explorer

Python + Streamlit MVP for local semantic search, optional Snowflake Cortex Search, and automatic discovery of recurring insurance-claim patterns.

Local search uses Snowflake for ingestion and then reads claim documents, embeddings, and metadata from persistent ChromaDB. The optional Cortex Search mode queries a configured Snowflake Cortex Search service directly and does not require a local index.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The public repository includes the smallest local embedding model and the local reranker:

```text
models/embeddings/multilingual-e5-small/
models/rerankers/mmarco-mMiniLMv2-L12-H384-v1/
```

The app scans `models/embeddings/` and `models/rerankers/` at startup. Add another local model folder there and it appears in Streamlit without changing code. Model scanning does not load weights; weights are loaded only for indexing, search, or reranking. The app expects local Sentence Transformers models and does not call an external embedding or reranking API at runtime.

## Run the Local Demo

The repository includes a 100-row dummy claims table at `data/dummy_claims.csv`, with varied descriptions, causes of loss, lines of business, currencies, countries, and claim severities. Build a completely local Chroma index, discover claim patterns, and run a sample semantic search with:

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

Only `claim_id` and `description` are required. Set any optional metadata mapping to an empty string to skip selecting, embedding, filtering, and rendering that field. `row_limit` is optional; when set, indexing uses `SAMPLE (N ROWS)` to load a random Snowflake subset instead of the full table.

## Snowflake Cortex Search

Cortex Search is disabled by default. When enabled, `Snowflake Cortex` appears as a fourth Similar Claims retrieval mode alongside Semantic, BM25, and Hybrid. Cortex mode uses Snowflake's managed hybrid retrieval and reranking through the Python API; it does not load a local embedding model or Chroma collection.

The setup walkthrough is in [`notebooks/cortex_search_setup.ipynb`](notebooks/cortex_search_setup.ipynb). It covers:

- Creator and application-role grants.
- An optional dedicated X-Small refresh warehouse.
- Canonical claim columns, filterable attributes, and a text primary key.
- Explicit Cortex service creation and validation with `SEARCH_PREVIEW`.
- Low-latency application queries with `snowflake.core.Root`.
- Component scores, request IDs, owner-rights security, and ongoing service cost.

After the notebook creates and validates the service, enable it in `app_config.toml`:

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
- Builds event-focused embedding text.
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

## Build Claim Patterns

```powershell
python -m scripts.build_clusters
```

This discovers recurring patterns from the active local Chroma index with HDBSCAN. Pattern counts are inferred from the data; claims that do not belong to a stable group remain explicitly unclassified. By default, claim description, damaged object, and cause of loss are all treated as free text. Each selected field contributes both a fresh semantic embedding and exact TF-IDF keyword features; no selected text field is one-hot encoded.

The balanced resolution is intended for normal use. Broad and detailed presets change the minimum evidence required for a stable pattern without asking a claims manager to choose a cluster count:

```powershell
python -m scripts.build_clusters --resolution broad
python -m scripts.build_clusters --resolution detailed --model-key multilingual-e5-base
python -m scripts.build_clusters --line-of-business Property --min-cluster-size 6 --min-samples 3
python -m scripts.build_clusters --text-fields claim_description cause_of_loss --field-weight claim_description=3 --field-weight cause_of_loss=1 --semantic-weight 0.6
```

The Explorer starts with an analysis setup where you can cluster the full portfolio or one selected line of business, select any combination of the three text fields, assign their relative weights, and set the semantic-versus-keyword balance. It also provides Broad, Balanced, and Detailed presets with optional HDBSCAN minimum-cluster-size and minimum-samples overrides. Scope only limits which claims enter the run; line of business is not a clustering feature. The command-line workflow exposes the same recipe controls. Each run updates local Chroma metadata for the active scope and writes schema-v6 summary and UMAP artifacts without opening a Snowflake connection.

The **Claims Pattern Explorer** presents the analysis setup before the map and runs only after `Analyze patterns` is clicked. The result includes a classic UMAP scatterplot, pattern detail, currency-separated financials, and a searchable claim table. HDBSCAN determines stable groups in the original feature space; UMAP is used only for visualization.

## Run the App

```powershell
python -m streamlit run app/streamlit_app.py
```

Pages:

- Index Setup
- Similar Claims Search
- Claims Pattern Explorer
- Data & Embedding Diagnostics

The page selector renders one workflow at a time, so page-specific filters stay isolated. Each local search, pattern, or diagnostics page can choose its embedding model independently. Search supports semantic, BM25, and hybrid local retrieval modes, optional local cross-encoder reranking, and the feature-gated Snowflake Cortex mode. Claims Pattern Explorer discovers and reviews recurring loss patterns without requiring a manager to configure clustering parameters. Diagnostics includes a local smoke-test button for the active embedding model.

## Tests

```powershell
pytest
```

## Notes

- Claims with blank descriptions are excluded from semantic indexing and counted in diagnostics.
- Claim ID, handler-like fields, payment amounts, reserve amounts, and statuses are metadata, not embedding text.
- BM25 and cross-encoder reranking are local experiment options for comparing search setups.
- Cross-encoder reranking may be slower on CPU.
- HDBSCAN patterns, trend signals, confidence values, and anomaly rankings are exploratory and should not be treated as authoritative business classifications.
