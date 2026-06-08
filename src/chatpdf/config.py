import os
from dotenv import load_dotenv

load_dotenv()

# Voyage powers embeddings, Claude powers generation; each SDK reads its key from env.
VOYAGE_API_KEY = os.environ.get("VOYAGE_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
DATABASE_URL = os.environ["DATABASE_URL"]

EMBEDDING_MODEL = "voyage-3.5-lite"
EMBEDDING_DIMS = 1024            # must match the vector(N) column in db.py
CHAT_MODEL = "claude-haiku-4-5"  # claude-opus-4-8 for higher answer quality

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 2
RELEVANCE_MAX_DISTANCE = 0.55    # only answer if the nearest chunk is within this cosine distance
