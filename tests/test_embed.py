# Tests with the Voyage client stubbed — no network in unit tests. We patch
# chatpdf.embed._get_client so embed_texts/embed_query never hit the API; we're
# testing our batching + the document/query asymmetry, not Voyage.
import pytest
import unittest
from unittest.mock import patch, MagicMock
from chatpdf.embed import embed_texts, embed_query
from chatpdf.config import EMBEDDING_DIMS


def fake_embed(texts, **kwargs):
  """Stand in for client.embed(...): returns an object whose .embeddings is one
  EMBEDDING_DIMS-length vector per input text (sized to THIS batch)."""
  response = MagicMock()
  response.embeddings = [[0.0] * EMBEDDING_DIMS for _ in texts]
  return response


class TestEmbed(unittest.TestCase):
  def test_returns_one_vector_per_text(self):
    with patch("chatpdf.embed._get_client") as mock_get:
      mock_get.return_value.embed.side_effect = fake_embed
      result = embed_texts(["text1", "text2"])

    self.assertEqual(len(result), 2)
    for vec in result:
      self.assertEqual(len(vec), EMBEDDING_DIMS)

  def test_batches_250_texts_into_3_calls(self):
    texts = [f"text{i}" for i in range(250)]
    with patch("chatpdf.embed._get_client") as mock_get:
      client = mock_get.return_value
      client.embed.side_effect = fake_embed
      result = embed_texts(texts)

    self.assertEqual(len(result), 250)
    self.assertEqual(client.embed.call_count, 3)  # 100 + 100 + 50

  def test_documents_use_document_input_type(self):
    with patch("chatpdf.embed._get_client") as mock_get:
      client = mock_get.return_value
      client.embed.side_effect = fake_embed
      embed_texts(["text1"])

    _, kwargs = client.embed.call_args
    assert kwargs.get("input_type") == "document"

  def test_embed_query_returns_flat_vector(self):
    with patch("chatpdf.embed._get_client") as mock_get:
      mock_get.return_value.embed.side_effect = fake_embed
      result = embed_query("hello")

    self.assertEqual(len(result), EMBEDDING_DIMS)

  def test_embed_query_uses_query_input_type(self):
    with patch("chatpdf.embed._get_client") as mock_get:
      client = mock_get.return_value
      client.embed.side_effect = fake_embed
      embed_query("hello")

    # The asymmetry that makes Voyage retrieval better: queries != documents.
    _, kwargs = client.embed.call_args
    assert kwargs.get("input_type") == "query"

  def test_empty_query_raises(self):
    with pytest.raises(ValueError, match="query must not be empty"):
      embed_query("")
