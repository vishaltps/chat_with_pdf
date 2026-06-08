from dataclasses import dataclass
from chatpdf.db import get_connection
from chatpdf.embed import embed_query


@dataclass
class RetrievedChunk:
  content: str
  page_number: int
  distance: float  # cosine distance; lower is more similar


_SEARCH_SQL = """
    SELECT content, page_number, embedding <=> %s AS distance
    FROM chunks
    ORDER BY distance
    LIMIT %s
"""


def retrieve(question: str, top_k: int, conn=None, explain: bool = False) -> list[RetrievedChunk]:
  """Embed the question and return the top_k nearest chunks, nearest first."""
  is_local_conn = conn is None
  active_conn = conn if conn else get_connection()
  query_vec = "[" + ",".join(map(str, embed_query(question))) + "]"
  try:
    with active_conn.cursor() as cur:
      if explain:  # debug: see whether the HNSW index is used
        cur.execute("EXPLAIN ANALYZE " + _SEARCH_SQL, (query_vec, top_k))
        print("\n".join(row[0] for row in cur.fetchall()))
      cur.execute(_SEARCH_SQL, (query_vec, top_k))
      rows = cur.fetchall()
    return [RetrievedChunk(*row) for row in rows]
  finally:
    if is_local_conn:
      active_conn.close()
