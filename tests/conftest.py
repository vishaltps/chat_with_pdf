import pytest
import psycopg
from dotenv import load_dotenv

# Load TEST env vars BEFORE importing chatpdf.config, so DATABASE_URL points at
# the test DB, not dev.
load_dotenv(".env.test", override=True)

from chatpdf.config import DATABASE_URL, EMBEDDING_DIMS


def init_test_schema():
    """Create the schema (idempotent via IF NOT EXISTS)."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id BIGSERIAL PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT,
                    page_count INT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cur.execute(f"""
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
            conn.commit()


def _truncate_all():
    """Wipe the test tables. lock_timeout turns a blocked TRUNCATE (e.g. a
    zombie connection from an interrupted run holding a lock) into a fast,
    clear error instead of an indefinite hang."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("SET lock_timeout = '5s';")
            # CASCADE drops chunk rows automatically due to FK constraints.
            # RESTART IDENTITY resets primary keys back to 1.
            cur.execute("TRUNCATE TABLE documents, chunks RESTART IDENTITY CASCADE;")
            conn.commit()


@pytest.fixture(scope="session")
def _schema():
    """Session-scoped schema setup. NOT autouse: it's only pulled in by db_conn,
    so pure unit tests (e.g. test_embed) never require Postgres at all."""
    if "test" not in DATABASE_URL:
        pytest.exit("CRITICAL: DATABASE_URL does not look like a test database! Aborting.")
    init_test_schema()
    yield


@pytest.fixture
def db_conn(_schema):
    """A clean database connection for DB-backed tests. Requesting this fixture
    is what opts a test into Postgres: schema is ensured once per session, and
    the tables are truncated before AND after each test so a crashed/interrupted
    run can't leave stale rows behind."""
    _truncate_all()
    with psycopg.connect(DATABASE_URL) as conn:
        yield conn
    _truncate_all()
