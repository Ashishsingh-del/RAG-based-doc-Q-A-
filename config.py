from pydantic_settings import BaseSettings
from typing import Optional, Literal


class Settings(BaseSettings):
    # App
    APP_NAME: str = "RAG Q&A Assistant"
    DEBUG: bool = False

    # LLM Provider
    LLM_PROVIDER: Literal["openai", "gemini"] = "openai"
    OPENAI_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None

    # OpenAI Models
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Gemini Models
    GEMINI_CHAT_MODEL: str = "gemini-1.5-flash"
    GEMINI_EMBEDDING_MODEL: str = "models/embedding-001"

    # Vector Store
    VECTOR_STORE: Literal["faiss", "pgvector"] = "faiss"
    FAISS_INDEX_PATH: str = "./data/faiss_index"

    # PostgreSQL (for pgVector)
    DATABASE_URL: Optional[str] = None
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "ragdb"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    # RAG Settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RESULTS: int = 5
    MAX_FILE_SIZE_MB: int = 50

    # Upload
    UPLOAD_DIR: str = "./data/uploads"

    class Config:
        env_file = ".env"
        case_sensitive = True

    @property
    def postgres_connection_string(self) -> str:
        return (
            self.DATABASE_URL
            or f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
              f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


settings = Settings()
