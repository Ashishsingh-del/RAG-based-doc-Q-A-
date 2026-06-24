import os
import uuid
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from app.core.config import settings
from app.core.llm import get_embeddings
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

# Simple metadata registry (JSON file for persistence)
METADATA_FILE = "./data/document_registry.json"


def _load_registry() -> Dict[str, Any]:
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_registry(registry: Dict[str, Any]):
    os.makedirs(os.path.dirname(METADATA_FILE), exist_ok=True)
    with open(METADATA_FILE, "w") as f:
        json.dump(registry, f, indent=2)


class DocumentIngestionService:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.embeddings = get_embeddings()

    def _load_document(self, file_path: str, filename: str) -> List[Document]:
        """Load document based on file extension."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext in [".docx", ".doc"]:
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Supported: PDF, TXT, DOCX")
        return loader.load()

    async def ingest_document(self, file_path: str, filename: str) -> Dict[str, Any]:
        """Full ingestion pipeline: load → chunk → embed → store."""
        doc_id = str(uuid.uuid4())
        logger.info(f"Ingesting document: {filename} → doc_id={doc_id}")

        # Load
        raw_docs = self._load_document(file_path, filename)
        logger.info(f"Loaded {len(raw_docs)} pages from {filename}")

        # Chunk
        chunks = self.text_splitter.split_documents(raw_docs)
        logger.info(f"Created {len(chunks)} chunks from {filename}")

        # Attach metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
            })

        # Embed and store
        vector_store = get_vector_store(self.embeddings)
        vector_store.add_documents(chunks, doc_id=doc_id)
        logger.info(f"Stored {len(chunks)} vectors for doc_id={doc_id}")

        # Save registry
        from datetime import datetime
        registry = _load_registry()
        registry[doc_id] = {
            "filename": filename,
            "chunks": len(chunks),
            "uploaded_at": datetime.utcnow().isoformat(),
        }
        _save_registry(registry)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunks_created": len(chunks),
            "message": f"Successfully ingested '{filename}' into {len(chunks)} chunks.",
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        registry = _load_registry()
        return [
            {"doc_id": k, **v}
            for k, v in registry.items()
        ]

    def delete_document(self, doc_id: str) -> bool:
        registry = _load_registry()
        if doc_id not in registry:
            return False
        vector_store = get_vector_store(self.embeddings)
        vector_store.delete_document(doc_id)
        del registry[doc_id]
        _save_registry(registry)
        return True
