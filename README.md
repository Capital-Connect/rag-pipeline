# Lara AI — Document Pipeline

A document ingestion pipeline that converts PDFs (and other sources) into chunked, embedded text, answers questions against those chunks locally, and persists them to a remote vector store (ChromaDB) via a FastAPI backend.

## Overview

The pipeline has four stages:

1. **Ingest** — convert a source file or URL into a structured `DoclingDocument` using [Docling](https://github.com/DS4SD/docling), with OCR disabled and table structure detection enabled.
2. **Chunk** — split the parsed document into retrievable text chunks, either hierarchically (by document structure) or with a hybrid tokenizer-aware strategy.
3. **Ask / Render** — locally embed chunks and run cosine-similarity search to answer questions, or render extracted images inline in a notebook.
4. **Save** — embed chunks remotely and persist them, with metadata, to a Chroma collection via the `/pipelines/rag` API endpoint.

```
file/URL → ingest() → DoclingDocument → chunk() → List[chunk] ─┬─→ ask_chunks() → local Q&A (notebook)
                                                                └─→ save()       → POST /pipelines/rag → Chroma
```

## Requirements

- Python 3.10+
- `docling`, `docling-core`
- `langchain-huggingface`
- `scikit-learn`, `numpy`
- `httpx`
- `tqdm`
- `python-dotenv`
- `IPython` (for `render_images` / notebook display)

Backend additionally requires:

- `fastapi`
- `chromadb`
- `pydantic`

## Configuration

Set the following in your `.env`:

| Variable | Description | Example |
|---|---|---|
| `MODEL` | HuggingFace embedding model name used for local embeddings (`ask_chunks`) | `sentence-transformers/all-MiniLM-L6-v2` |
| `UPLOAD_ENDPOINT` | URL of the backend's chunk-ingestion endpoint | `http://localhost:8000/pipelines/rag` |
| `CHROMA_COLLECTION` | Name of the Chroma collection to upsert into. **Must be 3–512 characters, `[a-zA-Z0-9._-]`, starting/ending alphanumeric.** | `lara_docs` |
| `CHROMA_PERSIST_DIR` | Filesystem path for Chroma's persistent storage (backend only) | `./chroma_data` |

> A missing or empty `CHROMA_COLLECTION` will cause Chroma to reject every save with a `Validation error: name ...` 500 — confirm it's set and actually passed into your container/runtime environment if running in Docker.

## Client Usage

```python
from pipeline import Pipeline

pipeline = Pipeline()

# 1. Ingest a PDF (local path or URL)
document = pipeline.ingest("report.pdf")

# 2. Chunk it
chunks = pipeline.chunk(document, mode="hybrid")  # or "hierarchical"

# 3a. Ask a question locally (no backend needed)
answer_md = pipeline.ask_chunks("What are the top investment characteristics?", chunks)
print(answer_md)

# 3b. Render any extracted images (Jupyter/IPython only)
pipeline.render_images(document)

# 4. Persist chunks to the backend / Chroma
result = pipeline.save(chunks)
print(result)  # {'saved': N, 'failed': 0, 'batches': 1}
```

### `Pipeline.ingest(source)`
Accepts a local file path or an HTTP(S) URL. Raises `FileNotFoundError` if a local path doesn't exist. Returns a `DoclingDocument`.

### `Pipeline.chunk(document, *, mode="hybrid")`
Returns a `List[Dict]`, each with:
- `text` — the chunk's plain text
- `meta` — Docling's exported chunk metadata (headings, source doc items, page provenance, origin filename, etc.)

### `Pipeline.ask_chunks(question, chunks, top_k=3)`
Embeds the question and all chunk texts **locally** (via `HuggingFaceEmbeddings`), ranks chunks by cosine similarity, and returns a Markdown-formatted answer citing the matching section, score, source filename, and page range. Does not call the backend — useful for quick local Q&A without persisting anything.

### `Pipeline.save(chunks, *, source=None, batch_size=16, timeout=30.0, max_retries=3, show_progress=True, endpoint=None)`
Sends chunks to the backend in batches for embedding + persistence into Chroma.

- `source` — optional label attached to all chunks in this call (e.g. document filename). If omitted, defaults to `meta.origin.filename` from the first chunk.
- `batch_size` — number of chunks per HTTP request.
- `max_retries` — retry attempts per batch on HTTP/timeout errors.
- `show_progress` — toggles a `tqdm` progress bar showing per-chunk save status (`ok`, `retry n/N`, `failed`).
- `endpoint` — overrides `settings.UPLOAD_ENDPOINT` for this call.

Returns a summary dict: `{"saved": int, "failed": int, "batches": int}`. Failed batches are logged but don't stop the remaining batches from being attempted.

### `Pipeline.render_images(document, width=260)`
Displays all extracted figures from the document inline (Jupyter/IPython), with captions and page badges. No-ops with a message if the document has no images.

## Backend API

### `POST /pipelines/rag`

Embeds and upserts a batch of chunks into the configured Chroma collection.

**Request body**

```json
{
  "chunks": [
    {
      "text": "chunk text...",
      "meta": { "headings": ["..."], "origin": { "filename": "doc.pdf" }, "...": "..." },
      "id": "optional-stable-id"
    }
  ],
}
```

- `chunks` is required, non-empty (otherwise `400`).
- `source` is optional (defaults to `null`).
- `id` per chunk is optional; if omitted, a UUID is generated. Supplying stable ids makes re-saving idempotent (upsert overwrites rather than duplicates).

**Response**

```json
{
  "saved": 13,
  "ids": ["...", "..."]
}
```

**Errors**

| Status | Cause |
|---|---|
| `400` | Empty `chunks` list |
| `422` | Request body doesn't match the schema (e.g. missing `chunks` key, wrong field names) |
| `500` | Embedding generation failed, or Chroma persistence failed (e.g. invalid/empty `CHROMA_COLLECTION` name) |

## Metadata Handling

Docling chunk metadata can contain nested structures (lists, dicts — e.g. `doc_items`, `prov`, `bbox`). Chroma only accepts scalar metadata values (`str`, `int`, `float`, `bool`), so the backend flattens anything else to its string representation before upserting:

```python
flat_meta = {
    k: v if isinstance(v, (str, int, float, bool)) else str(v)
    for k, v in meta.items()
}
```

If you need to filter/query on nested fields later (e.g. by page number or heading), pull those out into top-level scalar keys explicitly before saving, rather than relying on the stringified blob.

## Known Gotchas

- **Empty `CHROMA_COLLECTION`** → Chroma raises `Validation error: name: Expected a name containing 3-512 characters...`. Double-check the env var is set *and* actually injected into the running container (not just present in a local `.env` that Docker Compose isn't loading).
- **Tensor vs. list embeddings** — if your embedding service returns a `torch.Tensor` or `numpy.ndarray` instead of plain Python lists, convert with `.tolist()` before passing to `collection.upsert(...)`; Chroma's `embeddings` param does not accept tensors directly.
- **Schema field defaults** — `Optional[str]` fields in the request schema (like `source`) still require the key to be present unless given an explicit `= None` default; omitting the default causes spurious `422`s even when the field is logically optional.
- **Payload key names** — the client must send `{"chunks": [...], "source": ...}`; sending `{"items": [...]}` or omitting `source` entirely will both 422 against the current schema.