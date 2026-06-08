# Chat with PDF

A from-scratch **Retrieval-Augmented Generation (RAG)** pipeline for asking questions about PDF
documents and getting grounded, page-cited answers. Built end to end to learn how RAG actually
works — every stage (parsing, chunking, embedding, vector search, prompting, generation) is
hand-written rather than pulled from a framework.

```
Indexing:   PDF ─► parse ─► chunk ─► embed ─► store (Postgres + pgvector)
Querying:   question ─► embed ─► similarity search ─► build prompt ─► Claude ─► answer + citations
```

- **Embeddings:** Voyage AI (`voyage-3.5-lite`, 1024-d)
- **Vector store:** Postgres + [pgvector](https://github.com/pgvector/pgvector), cosine distance, HNSW index
- **Generation:** Claude (`claude-haiku-4-5` by default)
- **Interface:** a small CLI (`ingest`, `search`, `ask`, `chat`)

It only answers from the document: if the retrieved passages don't contain the answer, it declines
instead of hallucinating, and it cites the page for every claim.

## Requirements

- Python 3.13+ and [uv](https://docs.astral.sh/uv/)
- Docker (for Postgres + pgvector) — or a local Postgres with the `vector` extension
- API keys: [Voyage AI](https://dashboard.voyageai.com/) (embeddings) and
  [Anthropic](https://console.anthropic.com/) (generation)

## Setup

```bash
# 1. Clone and install dependencies
git clone <your-repo-url> chat-with-pdf
cd chat-with-pdf
uv sync

# 2. Start Postgres + pgvector and create the databases
docker run -d --name chatpdf-pg -e POSTGRES_PASSWORD=pdf -p 5432:5432 pgvector/pgvector:pg16
docker exec chatpdf-pg createdb -U postgres chatpdf        # app database
docker exec chatpdf-pg createdb -U postgres chatpdf_test   # test database

# 3. Configure environment
cp .env.example .env
#   then edit .env and fill in VOYAGE_API_KEY and ANTHROPIC_API_KEY
#   (DATABASE_URL already points at the Docker container above)

# 4. Create the schema (tables, vector extension, HNSW index)
uv run python -m chatpdf.db
```

> If port 5432 is already in use, map a different host port (e.g. `-p 5433:5432`) and update
> `DATABASE_URL` in `.env` to match.

## Usage

```bash
# Index a PDF
uv run python -m chatpdf.cli ingest path/to/document.pdf

# Ask a question — grounded answer with page citations
uv run python -m chatpdf.cli ask "What are the main findings?"

# Inspect retrieval directly (no LLM call): see which chunks match and how close
uv run python -m chatpdf.cli search "main findings" -k 5

# Interactive loop
uv run python -m chatpdf.cli chat
```

You can ingest multiple PDFs; retrieval searches across all of them. Re-ingesting the same filename
replaces the previous version.

## How it works

| Module | Responsibility |
|---|---|
| `parse.py` | PDF → `(page_number, text)` per page (via `pypdf`) |
| `chunk.py` | Page text → overlapping token-sized chunks, each tagged with its source page |
| `embed.py` | Text → vectors via Voyage (documents and queries use different `input_type`) |
| `ingest.py` | Orchestrates parse → chunk → embed → store, in one transaction |
| `retrieve.py` | Question → top-k nearest chunks by cosine distance |
| `prompt.py` | Chunks + question → a grounded, citation-enforcing prompt |
| `answer.py` | Retrieve → relevance gate → Claude → answer (declines without calling the LLM if nothing is relevant enough) |
| `cli.py` | Terminal entry point |

Tunable knobs live in `config.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `RELEVANCE_MAX_DISTANCE`,
and the model names. See [`EXPERIMENTS.md`](EXPERIMENTS.md) for how changing them affects retrieval
quality, citation precision, and the "I don't know" boundary.

## Tests

The suite is fully mocked for the embedding/LLM calls (no network, no cost) but uses a real test
database for the indexing/retrieval integration tests. Point it at `chatpdf_test`:

```bash
cp .env.example .env.test
#   set DATABASE_URL in .env.test to the chatpdf_test database
uv run python -m pytest
```

## Limitations & possible next steps

- **Citations don't name the source document** — with multiple PDFs, "(p. 2)" is ambiguous; a
  production version would carry the filename through retrieval into the citation.
- **No re-ranking** — results come straight from vector distance; a cross-encoder re-ranker would
  improve ordering.
- **Fixed-size chunking** — sentence/paragraph-aware splitting would preserve context better.
- **No evaluation harness** — quality is judged by hand; a labelled question set with automatic
  scoring would make tuning rigorous.
