import logging
from fastapi import APIRouter, HTTPException

from app.models.schemas import QuestionRequest, QuestionResponse
from app.services.qa_service import QAService

router = APIRouter()
logger = logging.getLogger(__name__)

qa_service = QAService()


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question against ingested documents.
    Performs semantic search to retrieve relevant chunks, then generates an answer using LLM.
    """
    try:
        response = await qa_service.answer_question(
            question=request.question,
            doc_id=request.doc_id,
            top_k=request.top_k or 5,
        )
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Q&A error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process question: {str(e)}")
