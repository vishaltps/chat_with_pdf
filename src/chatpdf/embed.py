import voyageai
from chatpdf.config import EMBEDDING_MODEL, EMBEDDING_DIMS

# Voyage embeds documents and queries with different input_type hints, so a
# question lands near the passages that answer it. Keep the two paths distinct.

_client = None


def _get_client() -> voyageai.Client:
    global _client
    if _client is None:
        _client = voyageai.Client()
    return _client


def _embed(texts: list[str], input_type: str) -> list[list[float]]:
    client = _get_client()
    result = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        response = client.embed(
            texts[i:i + batch_size],
            model=EMBEDDING_MODEL,
            input_type=input_type,
            output_dimension=EMBEDDING_DIMS,
        )
        result.extend(response.embeddings)
    return result


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed corpus passages — one EMBEDDING_DIMS vector per text, order preserved."""
    return _embed(texts, input_type="document")


def embed_query(query: str) -> list[float]:
    """Embed a single user question."""
    if not query:
        raise ValueError("query must not be empty")
    return _embed([query], input_type="query")[0]


if __name__ == "__main__":
    vec = embed_query("hello world")
    print(f"dim={len(vec)} first5={vec[:5]}")
