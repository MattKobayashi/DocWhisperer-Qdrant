# AGENTS.md

## Commands

- **Install**: `uv sync --dev` (Python `>=3.11, <3.12`; `pyproject.toml` and `uv.lock` are authoritative, `requirements.txt` is an unpinned secondary list)
- **Test**: `uv run pytest` (single test: `uv run pytest tests/test_config.py::test_default_config`)
- **Run app**: `uv run streamlit run app.py` (needs Qdrant reachable at `QDRANT_HOST:QDRANT_PORT`, default `localhost:6333`)
- **Local Qdrant**: `docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest`

Tests mock Qdrant and Hugging Face calls, so `uv run pytest` runs offline without Docker or `HF_TOKEN`. There are no CI workflows, lint, or typecheck scripts configured; `pyproject.toml` sets `pythonpath = ["."]` for pytest and `extraPaths = ["."]` for pyright.

## Architecture

Flat single-package repo imported from the root directory:

- `app.py` — Streamlit entrypoint. Isolates uploads per session using `st.session_state.document_namespace` (UUID hex), deduplicates uploads via `processed_upload_signatures`, caches Qdrant/model/index resources with `@st.cache_resource`, and filters both Qdrant point counts and LlamaIndex retrieval by `namespace`.
- `docwhisperer_config.py` — All environment variable parsing, validation, and defaults (`QDRANT_COLLECTION="ASM"`, `QDRANT_HOST="localhost"`, `QDRANT_PORT=6333`, `EMBED_MODEL_NAME="all-MiniLM-L12-v2"`, `MODEL_FORMAT="gguf"`, pinned Qwen3-14B GGUF defaults).
- `embedding_model.py` — Builds `HuggingFaceEmbedding` from config; shared by both ingestion and chat.
- `ingest.py` — Writes uploads to temp files, loads `.pdf` via `PDFReader` and all other extensions via `FlatReader`, attaches `metadata["namespace"]`, chunks with `SentenceSplitter(chunk_size=700, chunk_overlap=50)`, and indexes into Qdrant.
- `load_model.py` — Loads `gguf` (`ThinkingStrippingLlamaCPP`) or lazily imported `safetensors` (`ThinkingStrippingHuggingFaceLLM`), stripping `<think>...</think>` blocks in both `complete` and `stream_complete`.
- `upload_utils.py` — Reads upload bytes without leaving the file cursor moved, computes SHA-256 upload signatures, and validates file count and byte size limits.

## Gotchas

- **README vs code**: `README.md` says upload defaults are 5 PDFs, but `docwhisperer_config.py` defaults to `UPLOAD_MAX_FILES=20` and `UPLOAD_MAX_FILE_SIZE_MB=50`, and `app.py` accepts both `pdf` and `txt`.
- **Safetensors revision handling**: `load_safetensors_llm()` in `load_model.py` reads `os.getenv("MODEL_REVISION")` directly instead of `get_model_revision()`, so unset `MODEL_REVISION` stays unset instead of falling back to the pinned GGUF default revision. `MODEL_FILE` is ignored in `safetensors` mode.
- **Embedding consistency**: Ingestion and retrieval must use the same `EMBED_MODEL_NAME`; switching to a model with a different vector size requires recreating the Qdrant collection.
- **Metal workaround**: `app.py` sets `GGML_METAL_NO_RESIDENCY=1` inside `if __name__ == "__main__":` (workaround for `ggml-org/llama.cpp#22593`), so it only applies when run as the entrypoint, not on import.
- **Test coverage gap**: Unit tests cover `docwhisperer_config.py`, `ingest.py`, `load_model.py`, and `upload_utils.py`; there are no tests for `app.py`.
