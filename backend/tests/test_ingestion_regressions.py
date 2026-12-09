import hashlib
import hmac
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import ingest
from app.ingestion.pipeline import IngestionPipeline
from app.models.db_models import IngestionStatus
from app.models.db_models import ChunkType
from app.ingestion.embedding_store import load_known_hashes
from app.ingestion.embedder import EmbeddingService
from app.ingestion.chunker import CodeChunk


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ingest.settings, 'github_webhook_secret', 'test-webhook-secret')
    application = FastAPI()
    application.include_router(ingest.router)
    return TestClient(application)


def test_webhook_verifies_exact_bytes_and_rejects_tampering(client, monkeypatch):
    dispatch = Mock(return_value=SimpleNamespace(id='test-task'))
    monkeypatch.setattr(ingest.process_webhook, 'apply_async', dispatch)
    body = b'{"ref":"refs/heads/main", "repository": {"name":"demo"}}'
    signature = 'sha256=' + hmac.new(b'test-webhook-secret', body, hashlib.sha256).hexdigest()
    headers = {'content-type': 'application/json', 'x-hub-signature-256': signature}
    assert client.post('/ingest/webhook/github', content=body, headers=headers).status_code == 200
    dispatch.assert_called_once()
    dispatch.reset_mock()
    assert client.post('/ingest/webhook/github', content=body + b' ', headers=headers).status_code == 401
    assert client.post('/ingest/webhook/github', json={}).status_code == 401
    dispatch.assert_not_called()
    monkeypatch.setattr(ingest.settings, 'github_webhook_secret', '')
    assert client.post('/ingest/webhook/github', json={}).status_code == 503
    dispatch.assert_not_called()


def test_invalid_repo_uuid_is_validation_error(client):
    assert client.get('/ingest/repository/not-a-uuid/status').status_code == 422


@pytest.mark.asyncio
async def test_partial_embedding_results_are_not_reported_as_complete():
    pipeline = IngestionPipeline(AsyncMock(), 'test-repo')
    pipeline._mark_repo = AsyncMock()
    pipeline._get_repo = AsyncMock(return_value=object())
    pipeline.ingest_file = AsyncMock(side_effect=[
        {'status': 'skipped'}, {'status': IngestionStatus.PARTIAL},
    ])
    result = await pipeline.ingest_files([{'path': 'a.py'}, {'path': 'b.py'}])
    assert result['status'] == IngestionStatus.PARTIAL
    assert result['done'] == 1 and result['errors'] == 1
    pipeline._mark_repo.assert_awaited_with(IngestionStatus.PARTIAL, 50.0)


@pytest.mark.asyncio
async def test_parse_failure_does_not_reach_graph_or_embedding_storage():
    pipeline = IngestionPipeline(AsyncMock(), 'test-repo')
    pipeline._should_skip_file = AsyncMock(return_value=False)
    pipeline._get_or_create_file = AsyncMock()
    with pytest.raises(ValueError, match='Cannot index file'):
        await pipeline.ingest_file('broken.py', 'def broken(')
    pipeline._get_or_create_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_database_hash_keys_match_embedder_keys():
    chunk = CodeChunk(ChunkType.FUNCTION, 'def work(): return 42', 'work', 'api.py', 1, 1)
    row = SimpleNamespace(file_path='api.py', symbol_name='work', chunk_type=ChunkType.FUNCTION, chunk_hash=chunk.chunk_hash)
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(all=lambda: [row])
    known = await load_known_hashes(db, 'test-file')
    assert not EmbeddingService(known_hashes=known)._needs_reembed(chunk)
