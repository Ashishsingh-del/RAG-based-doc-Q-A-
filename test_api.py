import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch
import io


@pytest.fixture
def mock_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("VECTOR_STORE", "faiss")


@pytest.mark.asyncio
async def test_health_check():
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.asyncio
async def test_root():
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert "version" in response.json()


@pytest.mark.asyncio
async def test_list_documents_empty():
    from app.main import app
    with patch("app.services.ingestion.DocumentIngestionService.list_documents", return_value=[]):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/documents/")
    assert response.status_code == 200
    assert response.json()["total"] == 0


@pytest.mark.asyncio
async def test_upload_invalid_file_type():
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.csv", b"col1,col2\n1,2", "text/csv")},
        )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


@pytest.mark.asyncio
async def test_ask_question_no_docs():
    from app.main import app
    with patch("app.services.qa_service.QAService.answer_question") as mock_qa:
        from app.models.schemas import QuestionResponse
        mock_qa.return_value = QuestionResponse(
            question="What is RAG?",
            answer="No relevant documents found.",
            sources=[],
            doc_id=None,
            model_used="gpt-4o-mini",
            processing_time_ms=10.0,
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/qa/ask",
                json={"question": "What is RAG?"},
            )
    assert response.status_code == 200
    assert "answer" in response.json()


@pytest.mark.asyncio
async def test_ask_question_too_short():
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/qa/ask",
            json={"question": "Hi"},
        )
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_delete_nonexistent_document():
    from app.main import app
    with patch("app.services.ingestion.DocumentIngestionService.delete_document", return_value=False):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.delete("/api/v1/documents/nonexistent-id")
    assert response.status_code == 404
