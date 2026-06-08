import psycopg
from chatpdf.config import DATABASE_URL, EMBEDDING_DIMS

def get_connection():
    return psycopg.connect(DATABASE_URL)

def init_schema():
    conn = get_connection()
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id BIGSERIAL PRIMARY KEY,
            filename TEXT NOT NULL,
            title TEXT,
            page_count INT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # vector(N) is fixed at table creation; changing EMBEDDING_DIMS means recreating it.
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id BIGSERIAL PRIMARY KEY,
            document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            page_number INT,
            token_count INT,
            embedding VECTOR({EMBEDDING_DIMS}),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
    """)
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_schema()
