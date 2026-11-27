import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.orchestrator import app, load_database


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def temp_database(tmp_path):
    """Crea un database.json temporal para tests aislados."""
    db_data = {
        "AUTH-001": {"status": "authorized", "name": "Usuario Autorizado"},
        "DENY-002": {"status": "denied", "name": "Acceso Restringido"},
    }
    db_file = tmp_path / "database.json"
    db_file.write_text(json.dumps(db_data), encoding="utf-8")
    return db_file


def test_load_database(temp_database, monkeypatch):
    """Verifica que load_database lee correctamente el JSON."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    from src.orchestrator import load_database as ld
    data = ld()
    assert data["AUTH-001"]["status"] == "authorized"
    assert data["DENY-002"]["status"] == "denied"


def test_access_authorized(client, temp_database, monkeypatch):
    """Test acceso autorizado (status=success, mode=fast-track)."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    # Recargar DATABASE en el módulo
    import src.orchestrator as mod
    mod.DATABASE = mod.load_database()

    response = client.get("/api/v1/access/check", params={"identifier": "AUTH-001"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["mode"] == "fast-track"
    assert data["details"]["name"] == "Usuario Autorizado"
    assert "ai_report" in data


def test_access_denied(client, temp_database, monkeypatch):
    """Test acceso denegado (status=denied, mode=fast-track)."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    import src.orchestrator as mod
    mod.DATABASE = mod.load_database()

    response = client.get("/api/v1/access/check", params={"identifier": "DENY-002"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "denied"
    assert data["mode"] == "fast-track"
    assert data["details"]["name"] == "Acceso Restringido"
    assert "ai_report" in data


def test_access_not_found(client, temp_database, monkeypatch):
    """Test vehículo no registrado (status=warning, mode=ai-agent)."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    import src.orchestrator as mod
    mod.DATABASE = mod.load_database()

    response = client.get("/api/v1/access/check", params={"identifier": "NOEXISTE"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "warning"
    assert data["mode"] == "ai-agent"
    assert data["details"]["name"] == "Visitante / Sin registrar"
    assert "ai_report" in data


@pytest.mark.asyncio
async def test_ai_report_fallback_when_no_api_key(monkeypatch):
    """Test que ai_report usa fallback determinista sin LLM_API_KEY."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    from src.ai_analyzer import generate_access_report

    report = await generate_access_report("TEST-123", {"name": "Test", "status": "authorized"}, "success")
    assert "autorizado" in report.lower() or "registrado" in report.lower()

    report = await generate_access_report("TEST-123", {"name": "Test", "status": "denied"}, "denied")
    assert "denegado" in report.lower() or "restricción" in report.lower()

    report = await generate_access_report("TEST-123", None, "warning")
    assert "no registrado" in report.lower() or "verificación" in report.lower()


@pytest.mark.asyncio
async def test_ai_report_fallback_on_timeout(monkeypatch):
    """Test fallback cuando la llamada a LLM expira (timeout)."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    from src.ai_analyzer import generate_access_report

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        import httpx
        mock_post.side_effect = httpx.TimeoutException("Timeout")
        report = await generate_access_report("TEST-123", {"status": "authorized"}, "success")
        assert "autorizado" in report.lower() or "registrado" in report.lower()


@pytest.mark.asyncio
async def test_ai_report_fallback_on_network_error(monkeypatch):
    """Test fallback cuando hay error de red."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    from src.ai_analyzer import generate_access_report

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        import httpx
        mock_post.side_effect = httpx.RequestError("Network error")
        report = await generate_access_report("TEST-123", {"status": "authorized"}, "success")
        assert "autorizado" in report.lower() or "registrado" in report.lower()


@pytest.mark.asyncio
async def test_ai_report_fallback_on_http_error(monkeypatch):
    """Test fallback cuando la API devuelve error HTTP."""
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    from src.ai_analyzer import generate_access_report

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        import httpx
        mock_response = AsyncMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError("401", request=None, response=None)
        mock_post.return_value = mock_response
        report = await generate_access_report("TEST-123", {"status": "authorized"}, "success")
        assert "autorizado" in report.lower() or "registrado" in report.lower()


def test_invalid_identifier_empty(client, temp_database, monkeypatch):
    """Test identificador vacío/espacios devuelve warning (no registrado)."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    import src.orchestrator as mod
    mod.DATABASE = mod.load_database()

    response = client.get("/api/v1/access/check", params={"identifier": "   "})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "warning"
    assert data["mode"] == "ai-agent"


def test_case_insensitive_identifier(client, temp_database, monkeypatch):
    """Test que el identificador es case-insensitive."""
    monkeypatch.setattr("src.orchestrator.DB_PATH", temp_database)
    import src.orchestrator as mod
    mod.DATABASE = mod.load_database()

    response = client.get("/api/v1/access/check", params={"identifier": "auth-001"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"