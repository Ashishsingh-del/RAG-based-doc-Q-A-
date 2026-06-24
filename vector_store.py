import os
import logging
import json
from typing import List, Optional
from langchain.schema import Document
from langchain.schema.embeddings import Embeddings
from app.core.config import settings

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS-based vector store with document-level filtering."""

    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.index_path = settings.FAISS_INDEX_PATH
        self._store = None
        self._doc_chunk_map: dict = {}  # doc_id → list of chunk indices
        self._map_path = os.path.join(self.index_path, "doc_map.json")
        self._load_existing()

    def _load_existing(self):
        from langchain_community.vectorstores import FAISS
        index_file = os.path.join(self.index_path, "index.faiss")
        if os.path.exists(index_file):
            try:
                self._store = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                logger.info("Loaded existing FAISS index.")
            except Exception as e:
                logger.warning(f"Could not load FAISS index: {e}")
        if os.path.exists(self._map_path):
            with open(self._map_path) as f:
                self._doc_chunk_map = json.load(f)

    def _save_map(self):
        with open(self._map_path, "w") as f:
            json.dump(self._doc_chunk_map, f)

    def add_documents(self, documents: List[Document], doc_id: str):
        from langchain_community.vectorstores import FAISS
        if self._store is None:
            self._store = FAISS.from_documents(documents, self.embeddings)
        else:
            self._store.add_documents(documents)
        self._store.save_local(self.index_path)
        self._doc_chunk_map[doc_id] = len(documents)
        self._save_map()

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[tuple]:
        if self._store is None:
            return []
        results = self._store.similarity_search_with_relevance_scores(query, k=k * 3)
        if doc_id:
            results = [(doc, score) for doc, score in results if doc.metadata.get("doc_id") == doc_id]
        return results[:k]

    def delete_document(self, doc_id: str):
        # FAISS doesn't support in-place delete; rebuild index without that doc_id
        if self._store is None:
            return
        from langchain_community.vectorstores import FAISS

        all_docs_with_scores = self._store.similarity_search_with_relevance_scores("", k=10000)
        remaining = [
            doc for doc, _ in all_docs_with_scores
            if doc.metadata.get("doc_id") != doc_id
        ]
        if remaining:
            self._store = FAISS.from_documents(remaining, self.embeddings)
            self._store.save_local(self.index_path)
        else:
            self._store = None
            import shutil
            shutil.rmtree(self.index_path, ignore_errors=True)
            os.makedirs(self.index_path, exist_ok=True)
        self._doc_chunk_map.pop(doc_id, None)
        self._save_map()


class PGVectorStore:
    """pgVector-based vector store."""

    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.connection_string = (
            f"postgresql://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}"
            f"@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
        )

    def _get_store(self, collection: str = "documents"):
        from langchain_community.vectorstores import PGVector
        return PGVector(
            connection_string=self.connection_string,
            embedding_function=self.embeddings,
            collection_name=collection,
        )

    def add_documents(self, documents: List[Document], doc_id: str):
        store = self._get_store()
        store.add_documents(documents)

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[tuple]:
        store = self._get_store()
        if doc_id:
            filter_dict = {"doc_id": doc_id}
            results = store.similarity_search_with_relevance_scores(query, k=k, filter=filter_dict)
        else:
            results = store.similarity_search_with_relevance_scores(query, k=k)
        return results

    def delete_document(self, doc_id: str):
        store = self._get_store()
        # PGVector supports filtering deletion
        store.delete(filter={"doc_id": doc_id})


_store_instance = None


def get_vector_store(embeddings: Embeddings):
    global _store_instance
    if _store_instance is None:
        if settings.VECTOR_STORE == "pgvector":
            _store_instance = PGVectorStore(embeddings)
        else:
            _store_instance = FAISSVectorStore(embeddings)
    return _store_instance
