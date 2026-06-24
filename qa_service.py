import time
import logging
from typing import Optional, List

from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

from app.core.config import settings
from app.core.llm import get_llm, get_embeddings
from app.services.vector_store import get_vector_store
from app.models.schemas import QuestionResponse, SourceChunk

logger = logging.getLogger(__name__)

RAG_PROMPT = ChatPromptTemplate.from_template("""
You are a helpful AI assistant answering questions based on provided documents.
Use ONLY the context below to answer the question. If the context doesn't contain
enough information, say "I don't have enough information in the provided documents
to answer this question."

Context:
{context}

Question: {question}

Answer (be concise and cite specific parts of the context when relevant):
""")


class QAService:
    def __init__(self):
        self.llm = get_llm()
        self.embeddings = get_embeddings()
        self.vector_store = get_vector_store(self.embeddings)

    async def answer_question(
        self,
        question: str,
        doc_id: Optional[str] = None,
        top_k: int = 5,
    ) -> QuestionResponse:
        start = time.time()

        # Retrieve relevant chunks
        results = self.vector_store.similarity_search(
            query=question,
            k=top_k,
            doc_id=doc_id,
        )

        if not results:
            return QuestionResponse(
                question=question,
                answer="No relevant documents found. Please upload documents first.",
                sources=[],
                doc_id=doc_id,
                model_used=settings.OPENAI_CHAT_MODEL if settings.LLM_PROVIDER == "openai" else settings.GEMINI_CHAT_MODEL,
                processing_time_ms=round((time.time() - start) * 1000, 2),
            )

        # Build context string
        context_parts = []
        sources: List[SourceChunk] = []

        for doc, score in results:
            context_parts.append(
                f"[Source: {doc.metadata.get('filename', 'unknown')} | "
                f"Chunk {doc.metadata.get('chunk_index', '?')}]\n{doc.page_content}"
            )
            sources.append(SourceChunk(
                content=doc.page_content[:500],
                filename=doc.metadata.get("filename", "unknown"),
                chunk_index=doc.metadata.get("chunk_index", 0),
                score=round(float(score), 4),
            ))

        context = "\n\n---\n\n".join(context_parts)

        # Build RAG chain
        chain = (
            {"context": lambda _: context, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

        answer = await chain.ainvoke(question)

        model_used = (
            settings.OPENAI_CHAT_MODEL
            if settings.LLM_PROVIDER == "openai"
            else settings.GEMINI_CHAT_MODEL
        )

        return QuestionResponse(
            question=question,
            answer=answer,
            sources=sources,
            doc_id=doc_id,
            model_used=model_used,
            processing_time_ms=round((time.time() - start) * 1000, 2),
        )
