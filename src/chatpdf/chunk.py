from dataclasses import dataclass
from functools import lru_cache
from tiktoken import get_encoding


@lru_cache(maxsize=1)
def _tokenizer():
  # cl100k_base is a stable proxy for sizing chunks; tiktoken has no Voyage
  # encoding and chunk size only needs to be approximate.
  return get_encoding("cl100k_base")

@dataclass
class Chunk:
  content: str
  page_number: int
  chunk_index: int
  token_count: int

def chunk_pages(pages: list[tuple[int, str]], chunk_size: int, overlap: int) -> list[Chunk]:
  """Split page text into ~chunk_size-token windows with `overlap` tokens shared
  between neighbours, keeping each chunk's source page and a running index."""
  if overlap >= chunk_size:
    raise ValueError("overlap must be less than chunk_size")
  tokenizer = _tokenizer()
  chunks = []
  index = 0
  for page_number, text in pages:
    tokens = tokenizer.encode(text)
    for start in range(0, len(tokens), chunk_size - overlap):
      window = tokens[start:start + chunk_size]
      chunks.append(Chunk(tokenizer.decode(window), page_number, index, len(window)))
      index += 1
  return chunks
