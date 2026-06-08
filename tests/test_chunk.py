import pytest
from chatpdf.chunk import chunk_pages

def test_long_single_page_produces_multiple_chunks():
  chunks = chunk_pages([(1, "word " * 200)], 100, 20)
  assert len(chunks) > 1
  assert chunks[0].page_number == 1
  assert chunks[0].chunk_index == 0
  assert chunks[1].page_number == 1
  assert chunks[1].chunk_index == 1

def test_consecutive_chunks_share_overlap_tokens():
  chunks = chunk_pages([(1, "word " * 200)], 100, 20)
  assert chunks[1].content[:40] in chunks[0].content

def test_every_chunk_page_number_is_one_that_existed_in_input():
  chunks = chunk_pages([(1, "word " * 200)], 100, 20)
  assert all(chunk.page_number == 1 for chunk in chunks)

def test_chunk_index_is_0_1_2_with_no_gaps():
  chunks = chunk_pages([(1, "word " * 200)], 100, 20)
  assert chunks[0].chunk_index == 0
  assert chunks[1].chunk_index == 1
  assert chunks[2].chunk_index == 2

def test_short_text_produces_exactly_one_chunk():
  chunks = chunk_pages([(1, "just a short sentence")], 100, 20)
  assert len(chunks) == 1

def test_overlap_must_be_less_than_chunk_size():
  with pytest.raises(ValueError, match="overlap must be less than chunk_size"):
    chunk_pages([(1, "word " * 200)], 100, 101)