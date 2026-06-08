from pathlib import Path
import psycopg
from pgvector.psycopg import register_vector
from chatpdf.db import get_connection
from chatpdf.parse import extract_pages
from chatpdf.embed import embed_texts
from chatpdf.chunk import chunk_pages
from chatpdf.config import CHUNK_OVERLAP, CHUNK_SIZE


def ingest_pdf(pdf_path: str, conn: psycopg.Connection = None) -> int:
    """Parse, chunk, embed and store a PDF; return the new document id.

    Re-ingesting the same filename replaces the previous document (chunks cascade
    via the FK), so the corpus never accumulates duplicates.
    """
    path_object = Path(pdf_path)
    file_name = path_object.name
    title = path_object.stem

    # Parse/chunk/embed before opening a transaction: fail fast on a scanned PDF,
    # and don't hold DB locks during the slow embedding call.
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    embeddings = embed_texts([chunk.content for chunk in chunks])

    # The caller may inject a connection; only manage the lifecycle of our own.
    is_local_conn = conn is None
    active_conn = conn if conn else get_connection()
    register_vector(active_conn)

    try:
        with active_conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE filename = %s", (file_name,))
            cur.execute(
                """
                INSERT INTO documents (filename, title, page_count)
                VALUES (%s, %s, %s) RETURNING id
                """,
                (file_name, title, len(pages)),
            )
            doc_id = cur.fetchone()[0]

            with cur.copy(
                """
                COPY chunks (document_id, chunk_index, content, page_number, token_count, embedding)
                FROM STDIN
                """
            ) as copy:
                for chunk, embedding in zip(chunks, embeddings):
                    vector_literal = "[" + ",".join(map(str, embedding)) + "]"
                    copy.write_row((
                        doc_id,
                        chunk.chunk_index,
                        chunk.content,
                        chunk.page_number,
                        chunk.token_count,
                        vector_literal,
                    ))

        if is_local_conn:
            active_conn.commit()
        return doc_id
    except Exception:
        # Roll back so we never leave an idle-in-transaction connection holding locks.
        if is_local_conn:
            active_conn.rollback()
        raise
    finally:
        if is_local_conn:
            active_conn.close()
