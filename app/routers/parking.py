from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from typing import List, Optional
import cv2
import time
import json
import os
import numpy as np
from app.services.parking_manager import parking_manager, CONFIG_PATH, EVENTS_LOG_PATH
from app.services.parking_vision import (
    ParkingVisionWorker,
    _abrir_camara,
    configurar_camara,
    BASE_IMAGE_PATH,
    _abrir_camara_con_fallback,
    listar_camaras_disponibles,
)


# Gestor de cámara persistente para calibración web
class CalibrationCamera:
    """Maneja una única instancia de cámara para calibración web, reutilizando la conexión."""
    def __init__(self):
        self.cap = None
        self.cam_index = 1
        self.backend_usado = None
        self._configured = False
    
    def start(self, cam_index: int = 1) -> bool:
        """Inicia la cámara si no está abierta, con fallback de backends e índices."""
        if self.cap is not None and self.cap.isOpened():
            if self.cam_index == cam_index:
                return True
            self.stop()
        
        # Usar fallback de backends e índices
        cap, backend, idx_real = _abrir_camara_con_fallback(cam_index)
        if cap is None:
            self.cap = None
            return False
        
        self.cap = cap
        self.cam_index = idx_real
        self.backend_usado = backend
        
        configurar_camara(self.cap)
        self._configured = True
        return True
    
    def read_frame(self):
        """Lee un frame de la cámara activa."""
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        return frame
    
    def stop(self):
        """Libera la cámara."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._configured = False
        self.backend_usado = None
    
    def is_active(self) -> bool:
        return self.cap is not None and self.cap.isOpened()


calibration_camera = CalibrationCamera()

router = APIRouter(prefix="/api/parking", tags=["Smart Parking"])
vision_worker = ParkingVisionWorker(cam_index=1)

# Estado de calibración web
calibracion_web = {
    "plazas": {},
    "plazas_definidas": [],
    "plaza_seleccionada": None,
    "puntos_actuales": [],
    "indice_plaza": 1,
    "activa": False,
    "frame_base": None,
    "origen": "servidor"
}


class AsignacionRequest(BaseModel):
    patente: str


class PuntoCalibracion(BaseModel):
    x: int
    y: int


class AdminPlazasConfig(BaseModel):
    cantidad: Optional[int] = None
    nombres: Optional[List[str]] = None
    prefijo: str = "P"


class SeleccionPlazaRequest(BaseModel):
    plaza_id: str


class RoiPlazaRequest(BaseModel):
    plaza_id: str
    puntos: List[List[int]]


def _decodificar_imagen_bytes(raw_bytes: bytes):
    """Decodifica bytes JPEG/PNG a un frame BGR de OpenCV."""
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _siguiente_plaza_pendiente(actual: Optional[str] = None) -> Optional[str]:
    """Devuelve la siguiente plaza definida que aún no tiene ROI asignado."""
    definidas = calibracion_web.get("plazas_definidas") or []
    calibradas = calibracion_web.get("plazas") or {}
    if not definidas:
        return None
    start_idx = 0
    if actual in definidas:
        start_idx = (definidas.index(actual) + 1) % len(definidas)
    orden = definidas[start_idx:] + definidas[:start_idx]
    for pid in orden:
        if pid not in calibradas:
            return pid
    return None


def _serializar_estado_calibracion() -> dict:
    """Devuelve el estado de calibración listo para serializar en JSON."""
    definidas = list(calibracion_web.get("plazas_definidas") or [])
    plazas = dict(calibracion_web.get("plazas") or {})
    return {
        "activa": bool(calibracion_web.get("activa")),
        "tiene_frame_base": calibracion_web.get("frame_base") is not None,
        "tiene_plano_guardado": os.path.exists(BASE_IMAGE_PATH),
        "plazas_definidas": definidas,
        "plazas": plazas,
        "plaza_seleccionada": calibracion_web.get("plaza_seleccionada"),
        "puntos_actuales": list(calibracion_web.get("puntos_actuales") or []),
        "origen": calibracion_web.get("origen", "servidor"),
        "total_definidas": len(definidas),
        "total_calibradas": len(plazas),
    }


def _iniciar_estado_calibracion(frame: np.ndarray, origen: str, cam_index: Optional[int] = None, conservar_plazas: bool = False):
    """Inicializa una sesión de calibración preservando las plazas administradas."""
    definidas = list(calibracion_web.get("plazas_definidas") or [])
    sel_actual = calibracion_web.get("plaza_seleccionada")
    if not conservar_plazas:
        calibracion_web["plazas"] = {}
    calibracion_web["puntos_actuales"] = []
    calibracion_web["indice_plaza"] = 1
    calibracion_web["activa"] = True
    calibracion_web["cam_index"] = cam_index
    calibracion_web["frame_base"] = frame.copy()
    calibracion_web["origen"] = origen
    if sel_actual in definidas:
        calibracion_web["plaza_seleccionada"] = sel_actual
    else:
        calibracion_web["plaza_seleccionada"] = _siguiente_plaza_pendiente() or (definidas[0] if definidas else None)


def _dibujar_overlay_calibracion(frame: np.ndarray) -> np.ndarray:
    """Dibuja las plazas calibradas (resaltando la seleccionada) y puntos actuales."""
    vista = frame.copy()
    seleccionada = calibracion_web.get("plaza_seleccionada")
    for pid, pts in calibracion_web["plazas"].items():
        es_sel = pid == seleccionada
        color = (255, 200, 0) if es_sel else (0, 255, 0)
        grosor = 3 if es_sel else 2
        poly = np.array(pts, np.int32)
        cv2.polylines(vista, [poly], True, color, grosor)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        cv2.putText(vista, pid, (max(5, cx - 18), max(20, cy + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for pt in calibracion_web["puntos_actuales"]:
        cv2.circle(vista, tuple(pt), 6, (0, 255, 255), -1)
    return vista


@router.get("/camaras")
def listar_camaras():
    """Lista las cámaras detectables por OpenCV en el servidor."""
    estaba_calib = calibration_camera.is_active()
    estaba_monitor = vision_worker.running
    if estaba_calib or estaba_monitor:
        return {
            "camaras": [],
            "ocupada_por_servidor": True,
            "mensaje": "Hay una cámara abierta en el servidor; liberala primero para escanear todas."
        }
    camaras = listar_camaras_disponibles()
    return {"camaras": camaras, "ocupada_por_servidor": False}


@router.post("/camaras/liberar")
def liberar_camaras_servidor():
    """Libera cualquier cámara retenida por calibración o monitoreo en el servidor."""
    calibration_camera.stop()
    vision_worker.detener()
    return {"status": "ok", "mensaje": "Cámaras del servidor liberadas"}


@router.post("/monitor/iniciar")
def iniciar_monitor(cam_index: int = 1):
    calibration_camera.stop()
    vision_worker.cam_index = cam_index
    vision_worker.iniciar()
    return {"status": "Monitor de estacionamiento iniciado", "cam_index": cam_index}


@router.post("/monitor/detener")
def detener_monitor():
    vision_worker.detener()
    return {"status": "Monitor detenido"}


@router.post("/monitor/frame")
async def procesar_frame_monitor(request: Request):
    """Recibe un frame JPEG desde el navegador, detecta ocupación de plazas y devuelve el frame anotado."""
    raw_bytes = await request.body()
    frame = _decodificar_imagen_bytes(raw_bytes)
    if frame is None:
        raise HTTPException(status_code=400, detail="Imagen inválida o vacía")

    vista = vision_worker.procesar_frame(frame)
    if vista is None:
        raise HTTPException(
            status_code=400,
            detail="Falta calibración. Definí y guardá las plazas antes de iniciar el monitor."
        )

    ok, buffer = cv2.imencode(".jpg", vista)
    if not ok:
        raise HTTPException(status_code=500, detail="No se pudo codificar el frame procesado")

    resumen = parking_manager.obtener_estado()["resumen"]
    headers = {
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "X-Parking-Total": str(resumen["total"]),
        "X-Parking-Libres": str(resumen["libres"]),
        "X-Parking-Asignadas": str(resumen["asignadas"]),
        "X-Parking-Ocupadas": str(resumen["ocupadas"]),
    }
    return Response(content=buffer.tobytes(), media_type="image/jpeg", headers=headers)


@router.post("/asignar")
def asignar_plaza_ingreso(req: AsignacionRequest):
    return parking_manager.asignar_plaza(req.patente.upper().strip())


@router.get("/estado")
def estado_estacionamiento():
    return parking_manager.obtener_estado()


@router.get("/reportes")
def reportes_estacionamiento():
    return parking_manager.obtener_reporte()


@router.get("/video_feed")
def video_feed():
    def generar_frames():
        while True:
            if vision_worker.ultimo_frame_anotado is not None:
                _, buffer = cv2.imencode(".jpg", vision_worker.ultimo_frame_anotado)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            time.sleep(0.15)

    return StreamingResponse(generar_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


def _generar_frame_error(width: int = 640, height: int = 360, mensaje: str = "Sin frame de camara - revisa indice/permisos"):
    """Genera un frame JPEG con texto de error."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)  # Fondo gris oscuro
    cv2.putText(frame, mensaje, (30, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Cam index solicitado: {getattr(calibration_camera, 'cam_index', '?')}", (30, height // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    _, buffer = cv2.imencode(".jpg", frame)
    return buffer.tobytes()


@router.get("/calibrar/stream")
def calibrar_stream(cam_index: int = 1, width: int = 1280, height: int = 720):
    """Stream MJPEG en tiempo real para vista previa de calibración.
    Usa CalibrationCamera persistente; libera vision_worker si estaba activo.
    """
    if vision_worker.running:
        vision_worker.detener()

    if not calibration_camera.is_active() or calibration_camera.cam_index != cam_index:
        if not calibration_camera.start(cam_index):
            def generar_frames_error():
                while True:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" +
                        _generar_frame_error(width, height, "No se pudo abrir la camara - indice invalido o en uso") +
                        b"\r\n"
                    )
                    time.sleep(1.0)
            return StreamingResponse(
                generar_frames_error(),
                media_type="multipart/x-mixed-replace; boundary=frame",
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
            )

    def generar_frames():
        while True:
            frame = calibration_camera.read_frame()
            if frame is not None:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                _, buffer = cv2.imencode(".jpg", frame)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            else:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    _generar_frame_error(width, height, "Sin frame de camara - revisa indice/permisos") +
                    b"\r\n"
                )
            time.sleep(0.1)

    return StreamingResponse(
        generar_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )


# --- Endpoints de administración y calibración web ---
@router.post("/admin/plazas")
def admin_configurar_plazas(req: AdminPlazasConfig):
    """Define la lista de plazas administradas (por cantidad o nombres personalizados)."""
    if req.nombres is not None:
        limpios = []
        vistos = set()
        for nombre in req.nombres:
            pid = nombre.strip().upper()
            if pid and pid not in vistos:
                vistos.add(pid)
                limpios.append(pid)
        if not limpios:
            raise HTTPException(status_code=400, detail="Debés ingresar al menos una plaza válida")
        definidas = limpios
    elif req.cantidad is not None:
        if req.cantidad < 1 or req.cantidad > 100:
            raise HTTPException(status_code=400, detail="La cantidad de plazas debe estar entre 1 y 100")
        prefijo = (req.prefijo or "P").strip().upper() or "P"
        definidas = [f"{prefijo}{i}" for i in range(1, req.cantidad + 1)]
    else:
        raise HTTPException(status_code=400, detail="Indicá cantidad o lista de nombres de plazas")

    calibracion_web["plazas_definidas"] = definidas
    # Conservar únicamente ROIs de plazas que sigan existiendo
    calibracion_web["plazas"] = {
        pid: pts for pid, pts in calibracion_web["plazas"].items() if pid in definidas
    }
    calibracion_web["puntos_actuales"] = []
    calibracion_web["plaza_seleccionada"] = _siguiente_plaza_pendiente() or definidas[0]
    return {"status": "ok", **_serializar_estado_calibracion()}


@router.delete("/admin/plazas/{plaza_id}")
def admin_eliminar_plaza(plaza_id: str):
    """Elimina una plaza de la lista administrada y su ROI asociado si existiera."""
    pid = plaza_id.strip().upper()
    definidas = [p for p in (calibracion_web.get("plazas_definidas") or []) if p != pid]
    calibracion_web["plazas_definidas"] = definidas
    calibracion_web["plazas"].pop(pid, None)
    calibracion_web["puntos_actuales"] = []
    if calibracion_web.get("plaza_seleccionada") == pid:
        calibracion_web["plaza_seleccionada"] = _siguiente_plaza_pendiente() or (definidas[0] if definidas else None)
    return {"status": "ok", **_serializar_estado_calibracion()}


@router.get("/calibrar/estado")
def calibrar_estado():
    """Devuelve el estado actual de administración y calibración de plazas."""
    return _serializar_estado_calibracion()


@router.post("/calibrar/seleccionar")
def calibrar_seleccionar_plaza(req: SeleccionPlazaRequest):
    """Selecciona qué plaza se va a marcar con el mouse sobre el plano."""
    pid = req.plaza_id.strip().upper()
    if not pid:
        raise HTTPException(status_code=400, detail="Identificador de plaza inválido")
    definidas = calibracion_web.get("plazas_definidas") or []
    if definidas and pid not in definidas:
        raise HTTPException(status_code=404, detail=f"La plaza {pid} no está definida en el panel de administración")
    if not definidas:
        calibracion_web["plazas_definidas"] = [pid]
    calibracion_web["plaza_seleccionada"] = pid
    calibracion_web["puntos_actuales"] = []
    return {"status": "ok", **_serializar_estado_calibracion()}


@router.post("/calibrar/roi")
def calibrar_asignar_roi(req: RoiPlazaRequest):
    """Asigna directamente el ROI (4 esquinas) a la plaza seleccionada."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    pid = req.plaza_id.strip().upper()
    if not pid:
        raise HTTPException(status_code=400, detail="Identificador de plaza inválido")
    if len(req.puntos) != 4 or any(len(p) != 2 for p in req.puntos):
        raise HTTPException(status_code=400, detail="El ROI debe tener exactamente 4 puntos [x, y]")

    definidas = calibracion_web.get("plazas_definidas") or []
    if pid not in definidas:
        definidas.append(pid)
        calibracion_web["plazas_definidas"] = definidas

    calibracion_web["plazas"][pid] = [[int(p[0]), int(p[1])] for p in req.puntos]
    calibracion_web["puntos_actuales"] = []
    siguiente = _siguiente_plaza_pendiente(pid)
    calibracion_web["plaza_seleccionada"] = siguiente
    return {
        "status": "roi_guardado",
        "plaza": pid,
        "siguiente_plaza": siguiente,
        **_serializar_estado_calibracion(),
    }


@router.delete("/calibrar/roi/{plaza_id}")
def calibrar_eliminar_roi(plaza_id: str):
    """Elimina el ROI de una plaza específica para volver a marcarla."""
    pid = plaza_id.strip().upper()
    calibracion_web["plazas"].pop(pid, None)
    calibracion_web["puntos_actuales"] = []
    if pid in (calibracion_web.get("plazas_definidas") or []):
        calibracion_web["plaza_seleccionada"] = pid
    return {"status": "ok", "plaza_eliminada": pid, **_serializar_estado_calibracion()}


@router.post("/calibrar/usar_plano_guardado")
def calibrar_usar_plano_guardado():
    """Activa el modo calibración usando la última imagen base guardada en disco."""
    if not os.path.exists(BASE_IMAGE_PATH):
        raise HTTPException(status_code=404, detail="No existe ningún plano base guardado previamente")
    frame = cv2.imread(BASE_IMAGE_PATH)
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo leer el plano base guardado")

    calibration_camera.stop()
    if vision_worker.running:
        vision_worker.detener()

    _iniciar_estado_calibracion(frame, origen="disco", cam_index=None, conservar_plazas=True)
    _, buffer = cv2.imencode(".jpg", _dibujar_overlay_calibracion(frame))
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.post("/calibrar/iniciar")
def calibrar_iniciar(cam_index: int = 1):
    """Inicia modo calibración web desde cámara del servidor y congela el plano base."""
    if vision_worker.running:
        vision_worker.detener()

    if not calibration_camera.start(cam_index):
        raise HTTPException(status_code=500, detail="No se pudo abrir la cámara")

    frame = calibration_camera.read_frame()
    calibration_camera.stop()
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo capturar frame")

    _iniciar_estado_calibracion(frame, origen="servidor", cam_index=cam_index)

    _, buffer = cv2.imencode(".jpg", frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.post("/calibrar/iniciar_imagen")
async def calibrar_iniciar_imagen(request: Request):
    """Inicia modo calibración web a partir de un frame JPEG enviado por el navegador."""
    calibration_camera.stop()
    if vision_worker.running:
        vision_worker.detener()

    raw_bytes = await request.body()
    frame = _decodificar_imagen_bytes(raw_bytes)
    if frame is None:
        raise HTTPException(status_code=400, detail="Imagen base inválida o vacía")

    _iniciar_estado_calibracion(frame, origen="cliente", cam_index=None)

    _, buffer = cv2.imencode(".jpg", frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.get("/calibrar/frame")
def calibrar_frame():
    """Devuelve frame base de calibración con overlay de plazas y puntos."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")

    frame = calibracion_web.get("frame_base")
    if frame is None:
        frame = calibration_camera.read_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo capturar frame")

    vista = _dibujar_overlay_calibracion(frame)
    _, buffer = cv2.imencode(".jpg", vista)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.post("/calibrar/punto")
def calibrar_punto(punto: PuntoCalibracion):
    """Añade un punto de esquina a la plaza seleccionada (o secuencial si no hay lista administrada)."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    calibracion_web["puntos_actuales"].append([punto.x, punto.y])
    if len(calibracion_web["puntos_actuales"]) == 4:
        definidas = calibracion_web.get("plazas_definidas") or []
        pid = calibracion_web.get("plaza_seleccionada")
        if not pid:
            if definidas:
                pid = _siguiente_plaza_pendiente() or f"P{calibracion_web['indice_plaza']}"
            else:
                pid = f"P{calibracion_web['indice_plaza']}"
                calibracion_web["indice_plaza"] += 1
        if pid not in definidas:
            definidas.append(pid)
            calibracion_web["plazas_definidas"] = definidas

        calibracion_web["plazas"][pid] = calibracion_web["puntos_actuales"].copy()
        calibracion_web["puntos_actuales"].clear()
        siguiente = _siguiente_plaza_pendiente(pid)
        calibracion_web["plaza_seleccionada"] = siguiente
        return {
            "status": "plaza_completa",
            "plaza": pid,
            "siguiente_plaza": siguiente,
            "total_plazas": len(calibracion_web["plazas"]),
            **_serializar_estado_calibracion(),
        }
    return {
        "status": "punto_agregado",
        "plaza": calibracion_web.get("plaza_seleccionada"),
        "puntos_faltantes": 4 - len(calibracion_web["puntos_actuales"]),
    }


@router.post("/calibrar/guardar")
def calibrar_guardar():
    """Guarda la calibración en disco y recarga parking_manager y vision_worker."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    if not calibracion_web["plazas"]:
        raise HTTPException(status_code=400, detail="No hay plazas calibradas para guardar")

    frame = calibracion_web.get("frame_base")
    if frame is None:
        frame = calibration_camera.read_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo capturar imagen base")

    # Ordenar plazas guardadas respetando el orden definido en administración
    definidas = calibracion_web.get("plazas_definidas") or []
    plazas_ordenadas = {}
    for pid in definidas:
        if pid in calibracion_web["plazas"]:
            plazas_ordenadas[pid] = calibracion_web["plazas"][pid]
    for pid, pts in calibracion_web["plazas"].items():
        if pid not in plazas_ordenadas:
            plazas_ordenadas[pid] = pts

    os.makedirs("data", exist_ok=True)
    cv2.imwrite(BASE_IMAGE_PATH, frame)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"plazas": plazas_ordenadas}, f, indent=2)
    parking_manager.recargar_config()
    vision_worker.recargar_calibracion()
    calibracion_web["activa"] = False
    calibracion_web["frame_base"] = None
    calibration_camera.stop()
    return {
        "status": "ok",
        "plazas": plazas_ordenadas,
        "total_guardadas": len(plazas_ordenadas),
        "mensaje": f"Calibración guardada correctamente ({len(plazas_ordenadas)} plaza(s))",
    }


@router.post("/calibrar/reset")
def calibrar_reset():
    """Reinicia la calibración web completa: elimina archivos de configuración y limpia eventos."""
    global calibracion_web

    calibration_camera.stop()
    if vision_worker.running:
        vision_worker.detener()

    for path in (CONFIG_PATH, BASE_IMAGE_PATH, EVENTS_LOG_PATH):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

    calibracion_web = {
        "plazas": {},
        "plazas_definidas": [],
        "plaza_seleccionada": None,
        "puntos_actuales": [],
        "indice_plaza": 1,
        "activa": False,
        "frame_base": None,
        "origen": "servidor"
    }

    parking_manager.plazas.clear()
    parking_manager.eventos.clear()
    vision_worker.recargar_calibracion()

    try:
        with open(EVENTS_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump([], f)
    except OSError:
        pass

    return {"status": "ok", "message": "Calibración reiniciada completamente"}