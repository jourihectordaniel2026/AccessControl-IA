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


def test_permissions_policy_header_present(client):
    """Verifica que el servidor permita explícitamente camera=(self) en Permissions-Policy."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers.get("permissions-policy") == "camera=(self)"


def test_list_and_release_server_cameras(client, monkeypatch):
    """Verifica listado multi-cámara del servidor y liberación."""
    camaras_mock = [
        {"index": 0, "backend": "DSHOW", "width": 640, "height": 480, "label": "Servidor Cam 0"},
        {"index": 1, "backend": "DSHOW", "width": 1280, "height": 720, "label": "Servidor Cam 1"},
    ]
    monkeypatch.setattr("app.routers.parking.listar_camaras_disponibles", lambda: camaras_mock)

    resp = client.get("/api/parking/camaras")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["camaras"]) == 2
    assert data["ocupada_por_servidor"] is False

    resp_rel = client.post("/api/parking/camaras/liberar")
    assert resp_rel.status_code == 200
    assert resp_rel.json()["status"] == "ok"


def test_browser_calibration_and_monitor_frame_flow(client, tmp_path, monkeypatch):
    """Test de punta a punta: calibración desde imagen del navegador y detección en monitor."""
    import cv2
    import numpy as np
    import app.routers.parking as parking_router
    import app.services.parking_vision as parking_vision
    import app.services.parking_manager as parking_mgr_mod

    config_file = tmp_path / "plazas_config.json"
    base_img_file = tmp_path / "plano_vacio.jpg"
    events_file = tmp_path / "parking_events.json"

    monkeypatch.setattr(parking_mgr_mod, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_mgr_mod, "EVENTS_LOG_PATH", str(events_file))
    monkeypatch.setattr(parking_router, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_router, "EVENTS_LOG_PATH", str(events_file))
    monkeypatch.setattr(parking_router, "BASE_IMAGE_PATH", str(base_img_file))
    monkeypatch.setattr(parking_vision, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_vision, "BASE_IMAGE_PATH", str(base_img_file))

    parking_router.parking_manager.plazas.clear()
    parking_router.parking_manager.eventos.clear()
    parking_router.vision_worker.recargar_calibracion()

    # Crear imagen base vacía (240x320)
    base_img = np.full((240, 320, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", base_img)
    assert ok

    # 1. Enviar plano base desde el navegador
    resp_init = client.post(
        "/api/parking/calibrar/iniciar_imagen",
        content=buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert resp_init.status_code == 200
    assert resp_init.headers["content-type"].startswith("image/jpeg")

    # 2. Marcar 4 puntos de la plaza P1
    for x, y in [(50, 50), (150, 50), (150, 150), (50, 150)]:
        r = client.post("/api/parking/calibrar/punto", json={"x": x, "y": y})
        assert r.status_code == 200
    assert r.json()["status"] == "plaza_completa"

    # 3. Obtener frame con overlay
    resp_overlay = client.get("/api/parking/calibrar/frame")
    assert resp_overlay.status_code == 200

    # 4. Guardar calibración
    resp_save = client.post("/api/parking/calibrar/guardar")
    assert resp_save.status_code == 200
    assert config_file.exists()
    assert base_img_file.exists()

    # 5. Enviar frame vacío al monitor -> plaza LIBRE
    resp_empty = client.post(
        "/api/parking/monitor/frame",
        content=buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert resp_empty.status_code == 200
    assert resp_empty.headers["x-parking-libres"] == "1"
    assert resp_empty.headers["x-parking-ocupadas"] == "0"

    # 6. Enviar frame con vehículo simulado (rectángulo oscuro en P1) y distinta resolución -> OCUPADO
    occ_img = base_img.copy()
    cv2.rectangle(occ_img, (60, 60), (140, 140), (20, 20, 20), -1)
    occ_resized = cv2.resize(occ_img, (640, 480))
    ok2, buf2 = cv2.imencode(".jpg", occ_resized)
    assert ok2

    resp_occ = client.post(
        "/api/parking/monitor/frame",
        content=buf2.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert resp_occ.status_code == 200
    assert resp_occ.headers["x-parking-ocupadas"] == "1"


def test_abrir_camara_con_fallback_keeps_opened_capture(monkeypatch):
    """Verifica que _abrir_camara_con_fallback no libere el VideoCapture exitoso."""
    import numpy as np
    import app.services.parking_vision as pv

    class FakeCap:
        def __init__(self, idx, backend):
            self.released = False
            self.idx = idx

        def isOpened(self):
            return not self.released

        def read(self):
            return True, np.zeros((10, 10, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(pv.cv2, "VideoCapture", lambda idx, backend: FakeCap(idx, backend))
    cap, backend, idx = pv._abrir_camara_con_fallback(1)
    assert cap is not None
    assert idx == 1
    assert cap.released is False
    assert cap.isOpened() is True


def test_admin_plazas_validation_and_custom_names(client, tmp_path, monkeypatch):
    """Verifica configuración de cantidad, nombres personalizados y validaciones en admin."""
    import app.routers.parking as parking_router
    import app.services.parking_manager as parking_mgr_mod
    import app.services.parking_vision as parking_vision

    monkeypatch.setattr(parking_mgr_mod, "CONFIG_PATH", str(tmp_path / "plazas_config.json"))
    monkeypatch.setattr(parking_mgr_mod, "EVENTS_LOG_PATH", str(tmp_path / "parking_events.json"))
    monkeypatch.setattr(parking_router, "CONFIG_PATH", str(tmp_path / "plazas_config.json"))
    monkeypatch.setattr(parking_router, "EVENTS_LOG_PATH", str(tmp_path / "parking_events.json"))
    monkeypatch.setattr(parking_router, "BASE_IMAGE_PATH", str(tmp_path / "plano_vacio.jpg"))
    monkeypatch.setattr(parking_vision, "CONFIG_PATH", str(tmp_path / "plazas_config.json"))
    monkeypatch.setattr(parking_vision, "BASE_IMAGE_PATH", str(tmp_path / "plano_vacio.jpg"))
    client.post("/api/parking/calibrar/reset")

    # Cantidad inválida
    assert client.post("/api/parking/admin/plazas", json={"cantidad": 0}).status_code == 400
    assert client.post("/api/parking/admin/plazas", json={"cantidad": 101}).status_code == 400

    # Cantidad válida con prefijo
    resp = client.post("/api/parking/admin/plazas", json={"cantidad": 4, "prefijo": "P"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["plazas_definidas"] == ["P1", "P2", "P3", "P4"]
    assert data["plaza_seleccionada"] == "P1"

    # Nombres personalizados (incluyendo duplicados y minúsculas)
    resp_custom = client.post("/api/parking/admin/plazas", json={"nombres": ["p1", "p2", "m1", "p1"]})
    assert resp_custom.status_code == 200
    assert resp_custom.json()["plazas_definidas"] == ["P1", "P2", "M1"]

    # Seleccionar plaza inexistente -> 404
    assert client.post("/api/parking/calibrar/seleccionar", json={"plaza_id": "P99"}).status_code == 404


def test_multi_plaza_roi_admin_and_integrated_detection(client, tmp_path, monkeypatch):
    """Test integral: admin define 3 plazas, se calibran sus ROI por selección, se asignan patentes y el monitor detecta cada plaza."""
    import cv2
    import numpy as np
    import src.orchestrator as orch_mod
    import app.routers.parking as parking_router
    import app.services.parking_vision as parking_vision
    import app.services.parking_manager as parking_mgr_mod

    config_file = tmp_path / "plazas_config.json"
    base_img_file = tmp_path / "plano_vacio.jpg"
    events_file = tmp_path / "parking_events.json"
    db_file = tmp_path / "database.json"
    db_file.write_text(json.dumps({
        "AUTH-001": {"status": "authorized", "name": "Vehículo Uno"},
        "AUTH-002": {"status": "authorized", "name": "Vehículo Dos"},
    }), encoding="utf-8")

    monkeypatch.setattr(orch_mod, "DB_PATH", db_file)
    orch_mod.DATABASE = orch_mod.load_database()
    monkeypatch.setattr(parking_mgr_mod, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_mgr_mod, "EVENTS_LOG_PATH", str(events_file))
    monkeypatch.setattr(parking_router, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_router, "EVENTS_LOG_PATH", str(events_file))
    monkeypatch.setattr(parking_router, "BASE_IMAGE_PATH", str(base_img_file))
    monkeypatch.setattr(parking_vision, "CONFIG_PATH", str(config_file))
    monkeypatch.setattr(parking_vision, "BASE_IMAGE_PATH", str(base_img_file))

    client.post("/api/parking/calibrar/reset")

    # 1. Definir 3 plazas en panel de administración
    resp_admin = client.post("/api/parking/admin/plazas", json={"cantidad": 3, "prefijo": "P"})
    assert resp_admin.status_code == 200
    assert resp_admin.json()["plazas_definidas"] == ["P1", "P2", "P3"]

    # 2. Capturar imagen base (300x600)
    base_img = np.full((300, 600, 3), 220, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", base_img)
    assert ok
    assert client.post(
        "/api/parking/calibrar/iniciar_imagen",
        content=buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    ).status_code == 200

    # Verificar que iniciar_imagen preservó las 3 plazas administradas y seleccionó P1
    estado_calib = client.get("/api/parking/calibrar/estado").json()
    assert estado_calib["plazas_definidas"] == ["P1", "P2", "P3"]
    assert estado_calib["plaza_seleccionada"] == "P1"

    # 3. Seleccionar P2 manualmente y marcar su ROI por arrastre de rectángulo
    sel_p2 = client.post("/api/parking/calibrar/seleccionar", json={"plaza_id": "P2"})
    assert sel_p2.status_code == 200
    assert sel_p2.json()["plaza_seleccionada"] == "P2"

    roi_p2 = client.post("/api/parking/calibrar/roi", json={
        "plaza_id": "P2",
        "puntos": [[220, 40], [360, 40], [360, 220], [220, 220]],
    })
    assert roi_p2.status_code == 200
    # Debe avanzar automáticamente a P3 (siguiente pendiente tras P2)
    assert roi_p2.json()["siguiente_plaza"] == "P3"

    # Marcar P3 mediante 4 clics de esquina (modo puntos)
    for x, y in [(410, 40), (550, 40), (550, 220), (410, 220)]:
        r_pt = client.post("/api/parking/calibrar/punto", json={"x": x, "y": y})
        assert r_pt.status_code == 200
    assert r_pt.json()["status"] == "plaza_completa"
    assert r_pt.json()["plaza"] == "P3"
    # Envuelve automáticamente a P1 que aún faltaba
    assert r_pt.json()["siguiente_plaza"] == "P1"

    # Marcar P1 con ROI directo, borrarlo y volverlo a marcar
    assert client.post("/api/parking/calibrar/roi", json={
        "plaza_id": "P1",
        "puntos": [[30, 40], [170, 40], [170, 220], [30, 220]],
    }).status_code == 200
    del_p1 = client.delete("/api/parking/calibrar/roi/P1")
    assert del_p1.status_code == 200
    assert del_p1.json()["plaza_seleccionada"] == "P1"
    assert del_p1.json()["total_calibradas"] == 2

    roi_p1 = client.post("/api/parking/calibrar/roi", json={
        "plaza_id": "P1",
        "puntos": [[30, 40], [170, 40], [170, 220], [30, 220]],
    })
    assert roi_p1.status_code == 200
    assert roi_p1.json()["total_calibradas"] == 3
    assert roi_p1.json()["siguiente_plaza"] is None

    # 4. Guardar calibración y comprobar orden P1, P2, P3
    resp_save = client.post("/api/parking/calibrar/guardar")
    assert resp_save.status_code == 200
    saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
    assert list(saved_cfg["plazas"].keys()) == ["P1", "P2", "P3"]

    # 5. Ingreso por garita: AUTH-001 -> P1, AUTH-002 -> P2
    acc1 = client.get("/api/v1/access/check", params={"identifier": "AUTH-001"}).json()
    acc2 = client.get("/api/v1/access/check", params={"identifier": "AUTH-002"}).json()
    assert acc1["plaza_asignada"] == "P1"
    assert acc2["plaza_asignada"] == "P2"

    # 6. Simular vehículos estacionados en P2 (autorizado) y P3 (indebido sin asignación)
    live_img = base_img.copy()
    cv2.rectangle(live_img, (240, 60), (340, 200), (30, 30, 30), -1)  # P2
    cv2.rectangle(live_img, (430, 60), (530, 200), (30, 30, 30), -1)  # P3
    ok2, buf2 = cv2.imencode(".jpg", live_img)
    assert ok2

    resp_mon = client.post(
        "/api/parking/monitor/frame",
        content=buf2.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert resp_mon.status_code == 200
    assert resp_mon.headers["x-parking-total"] == "3"
    assert resp_mon.headers["x-parking-asignadas"] == "1"
    assert resp_mon.headers["x-parking-ocupadas"] == "2"

    estado = client.get("/api/parking/estado").json()
    plazas_by_id = {p["id"]: p for p in estado["plazas"]}
    assert plazas_by_id["P1"]["estado"] == "ASIGNADO"
    assert plazas_by_id["P2"]["estado"] == "OCUPADO"
    assert plazas_by_id["P2"]["patente_actual"] == "AUTH-002"
    assert plazas_by_id["P3"]["estado"] == "OCUPADO"
    assert plazas_by_id["P3"]["patente_actual"] is None

    reportes = client.get("/api/parking/reportes").json()
    assert reportes["alertas_ocupacion_indebida"] == 1