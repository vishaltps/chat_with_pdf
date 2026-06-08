from pathlib import Path
from unittest.mock import patch
from chatpdf.ingest import ingest_pdf
from chatpdf.parse import extract_pages
from chatpdf.chunk import chunk_pages
from chatpdf.config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_DIMS

SAMPLE = str(Path(__file__).parent / "fixtures" / "sample.pdf")


def mock_embeddings(texts):
  # One fake EMBEDDING_DIMS-length vector per input text, sized to the input.
  return [[0.0] * EMBEDDING_DIMS for _ in texts]


@patch("chatpdf.ingest.embed_texts", side_effect=mock_embeddings)
def test_ingest_pdf_populates_database(mock_embed, db_conn):
  # Derive what "correct" means by running the same parse+chunk the pipeline
  # uses — don't hardcode counts (chunks are NOT pages).
  pages = extract_pages(SAMPLE)
  expected_pages = len(pages)
  expected_chunks = len(chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP))
  assert expected_chunks > 0  # sanity: the fixture actually produces chunks

  doc_id = ingest_pdf(SAMPLE, conn=db_conn)

  with db_conn.cursor() as cur:
    # Exactly one document row, and its page_count matches the PDF.
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == 1

    cur.execute("SELECT page_count FROM documents WHERE id = %s;", (doc_id,))
    assert cur.fetchone()[0] == expected_pages

    # Chunk count matches what chunking actually produced.
    cur.execute("SELECT COUNT(*) FROM chunks WHERE document_id = %s;", (doc_id,))
    assert cur.fetchone()[0] == expected_chunks

    # The embedding round-tripped as a full-dimension vector (register_vector
    # returns it as a sequence, so len() is the real dimension).
    cur.execute("SELECT embedding FROM chunks WHERE document_id = %s LIMIT 1;", (doc_id,))
    stored_vector = cur.fetchone()[0]
    assert len(stored_vector) == EMBEDDING_DIMS


@patch("chatpdf.ingest.embed_texts", side_effect=mock_embeddings)
def test_ingest_pdf_is_idempotent_on_filename(mock_embed, db_conn):
  # Ingesting the same file twice replaces, not duplicates.
  ingest_pdf(SAMPLE, conn=db_conn)
  ingest_pdf(SAMPLE, conn=db_conn)

  with db_conn.cursor() as cur:
    cur.execute("SELECT COUNT(*) FROM documents;")
    assert cur.fetchone()[0] == 1
