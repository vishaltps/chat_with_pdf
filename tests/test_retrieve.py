# Integration tests for retrieve(). They use the real test DB (so pgvector's
# cosine operator is actually exercised) but STUB embed_query, so no network and
# fully deterministic vectors. The trick: we seed chunks with hand-built unit
# vectors whose cosine relationships we control exactly.
from unittest.mock import patch
from chatpdf.retrieve import retrieve, RetrievedChunk
from chatpdf.config import EMBEDDING_DIMS


def _unit(index: int) -> list[float]:
  """A 1-at-`index`, 0-elsewhere vector. Two different unit vectors are
  orthogonal, so cosine distance between them is 1; a unit vector to itself
  is 0. That gives us a known, unambiguous ranking."""
  v = [0.0] * EMBEDDING_DIMS
  v[index] = 1.0
  return v


def _seed_document(cur) -> int:
  cur.execute(
    "INSERT INTO documents (filename, title, page_count) VALUES (%s, %s, %s) RETURNING id",
    ("test.pdf", "test", 1),
  )
  return cur.fetchone()[0]


def _seed_chunk(cur, doc_id, idx, content, page_number, vector):
  literal = "[" + ",".join(map(str, vector)) + "]"
  cur.execute(
    """INSERT INTO chunks (document_id, chunk_index, content, page_number, token_count, embedding)
       VALUES (%s, %s, %s, %s, %s, %s)""",
    (doc_id, idx, content, page_number, len(content.split()), literal),
  )


@patch("chatpdf.retrieve.embed_query")
def test_retrieve_ranks_the_relevant_chunk_first(mock_embed_query, db_conn):
  # Query embedding points the same direction as the photosynthesis chunk.
  mock_embed_query.return_value = _unit(0)

  with db_conn.cursor() as cur:
    doc_id = _seed_document(cur)
    _seed_chunk(cur, doc_id, 0, "Photosynthesis converts sunlight into chemical energy.", 1, _unit(0))
    _seed_chunk(cur, doc_id, 1, "Tax law governs how personal income is assessed.", 2, _unit(1))

  results = retrieve("How do plants make energy?", top_k=2, conn=db_conn)

  # It actually embedded the question (same model/path as the documents).
  mock_embed_query.assert_called_once_with("How do plants make energy?")

  assert len(results) == 2
  assert isinstance(results[0], RetrievedChunk)
  # Nearest-first: the photosynthesis chunk wins, and distances ascend.
  assert "Photosynthesis" in results[0].content
  assert results[0].page_number == 1
  assert results[0].distance < results[1].distance


@patch("chatpdf.retrieve.embed_query")
def test_retrieve_respects_top_k(mock_embed_query, db_conn):
  mock_embed_query.return_value = _unit(0)

  with db_conn.cursor() as cur:
    doc_id = _seed_document(cur)
    for i in range(3):
      _seed_chunk(cur, doc_id, i, f"chunk number {i}", 1, _unit(i))

  results = retrieve("anything", top_k=2, conn=db_conn)

  assert len(results) == 2  # only top_k returned, even though 3 exist


@patch("chatpdf.retrieve.embed_query")
def test_retrieve_on_empty_db_returns_empty_list(mock_embed_query, db_conn):
  mock_embed_query.return_value = _unit(0)

  results = retrieve("anything", top_k=5, conn=db_conn)

  assert results == []
