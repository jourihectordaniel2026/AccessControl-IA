from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
import cv2
import time
import json
import os
import numpy as np
from app.services.parking_manager import parking_manager, CONFIG_PATH, EVENTS_LOG_PATH
from app.services.parking_vision import ParkingVisionWorker, _abrir_camara, configurar_camara, BASE_IMAGE_PATH, _abrir_camara_con_fallback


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
    "puntos_actuales": [],
    "indice_plaza": 1,
    "activa": False
}


class AsignacionRequest(BaseModel):
    patente: str


class PuntoCalibracion(BaseModel):
    x: int
    y: int


@router.post("/monitor/iniciar")
def iniciar_monitor(cam_index: int = 1):
    vision_worker.cam_index = cam_index
    vision_worker.iniciar()
    return {"status": "Monitor de estacionamiento iniciado", "cam_index": cam_index}


@router.post("/monitor/detener")
def detener_monitor():
    vision_worker.detener()
    return {"status": "Monitor detenido"}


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
    Usa CalibrationCamera persistente; si no está iniciada, la inicia automáticamente.
    Si no hay frame, devuelve frame de error para que el navegador siempre reciba imagen válida.
    """
    # Intentar iniciar la cámara con los parámetros solicitados
    if not calibration_camera.is_active() or calibration_camera.cam_index != cam_index:
        if not calibration_camera.start(cam_index):
            # No se pudo abrir cámara: generar stream de frames de error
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
                # Redimensionar si se especificaron dimensiones diferentes
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                _, buffer = cv2.imencode(".jpg", frame)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            else:
                # Frame de error si no hay imagen de la cámara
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


# --- Endpoints de calibración web ---
@router.post("/calibrar/iniciar")
def calibrar_iniciar(cam_index: int = 1):
    """Inicia modo calibración web y devuelve primer frame usando cámara persistente."""
    global calibracion_web
    calibracion_web = {
        "plazas": {},
        "puntos_actuales": [],
        "indice_plaza": 1,
        "activa": True,
        "cam_index": cam_index
    }
    
    if not calibration_camera.start(cam_index):
        raise HTTPException(status_code=500, detail="No se pudo abrir la cámara")
    
    frame = calibration_camera.read_frame()
    if frame is None:
        calibration_camera.stop()
        raise HTTPException(status_code=500, detail="No se pudo capturar frame")
    
    _, buffer = cv2.imencode(".jpg", frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.get("/calibrar/frame")
def calibrar_frame():
    """Devuelve frame actual con overlay de plazas y puntos usando cámara persistente."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    
    frame = calibration_camera.read_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo capturar frame")

    vista = frame.copy()
    for pid, pts in calibracion_web["plazas"].items():
        cv2.polylines(vista, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
        cv2.putText(vista, pid, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    for pt in calibracion_web["puntos_actuales"]:
        cv2.circle(vista, tuple(pt), 5, (0, 255, 255), -1)

    _, buffer = cv2.imencode(".jpg", vista)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.post("/calibrar/punto")
def calibrar_punto(punto: PuntoCalibracion):
    """Añade un punto de la plaza actual."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    calibracion_web["puntos_actuales"].append([punto.x, punto.y])
    if len(calibracion_web["puntos_actuales"]) == 4:
        pid = f"P{calibracion_web['indice_plaza']}"
        calibracion_web["plazas"][pid] = calibracion_web["puntos_actuales"].copy()
        calibracion_web["puntos_actuales"].clear()
        calibracion_web["indice_plaza"] += 1
        return {"status": "plaza_completa", "plaza": pid, "total_plazas": len(calibracion_web["plazas"])}
    return {"status": "punto_agregado", "puntos_faltantes": 4 - len(calibracion_web["puntos_actuales"])}


@router.post("/calibrar/guardar")
def calibrar_guardar():
    """Guarda la calibración en disco y recarga parking_manager."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    if not calibracion_web["plazas"]:
        raise HTTPException(status_code=400, detail="No hay plazas definidas")

    frame = calibration_camera.read_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="No se pudo capturar imagen base")

    cv2.imwrite(BASE_IMAGE_PATH, frame)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"plazas": calibracion_web["plazas"]}, f, indent=2)
    parking_manager.recargar_config()
    calibracion_web["activa"] = False
    calibration_camera.stop()
    return {"status": "ok", "plazas": calibracion_web["plazas"], "mensaje": "Calibración guardada correctamente"}


@router.post("/calibrar/reset")
def calibrar_reset():
    """Reinicia la calibración web completa: elimina archivos de configuración y limpia eventos."""
    global calibracion_web
    
    # Detener cámara persistente
    calibration_camera.stop()
    
    # Eliminar archivos de calibración si existen
    for path in (CONFIG_PATH, BASE_IMAGE_PATH, EVENTS_LOG_PATH):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass  # Ignorar errores de borrado
    
    # Limpiar estado en memoria
    calibracion_web = {
        "plazas": {},
        "puntos_actuales": [],
        "indice_plaza": 1,
        "activa": False
    }
    
    # Limpiar plazas y eventos en parking_manager
    parking_manager.plazas.clear()
    parking_manager.eventos.clear()
    
    # Escribir archivo de eventos vacío
    try:
        with open(EVENTS_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump([], f)
    except OSError:
        pass
    
    return {"status": "ok", "message": "Calibración reiniciada completamente"}