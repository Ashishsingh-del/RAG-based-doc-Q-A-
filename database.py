from app.core.config import settings
import logging
import os

logger = logging.getLogger(__name__)


async def init_db():
    """Initialize database based on chosen vector store."""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.FAISS_INDEX_PATH, exist_ok=True)

    if settings.VECTOR_STORE == "pgvector":
        await _init_pgvector()
    else:
        logger.info("Using FAISS vector store — no DB init needed.")


async def _init_pgvector():
    """Create pgVector extension and tables if not exists."""
    try:
        import asyncpg
        conn = await asyncpg.connect(
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            database=settings.POSTGRES_DB,
        )
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id SERIAL PRIMARY KEY,
                doc_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding vector(1536),
                metadata JSONB,
                created_at TIMESTAMP DEFAULT NOW()
            );
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_doc_id ON document_chunks(doc_id);
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_embedding ON document_chunks
            USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
        """)
        await conn.close()
        logger.info("pgVector initialized successfully.")
    except Exception as e:
        logger.warning(f"pgVector init skipped (will retry on first use): {e}")
