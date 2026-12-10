from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
import cv2
import time
import json
import os
import numpy as np
from app.services.parking_manager import parking_manager
from app.services.parking_vision import ParkingVisionWorker, _abrir_camara, configurar_camara, CONFIG_PATH, BASE_IMAGE_PATH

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


# --- Endpoints de calibración web ---
@router.post("/calibrar/iniciar")
def calibrar_iniciar(cam_index: int = 1):
    """Inicia modo calibración web y devuelve primer frame."""
    global calibracion_web
    calibracion_web = {
        "plazas": {},
        "puntos_actuales": [],
        "indice_plaza": 1,
        "activa": True,
        "cam_index": cam_index
    }
    cap = _abrir_camara(cam_index)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="No se pudo abrir la cámara")
    configurar_camara(cap)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise HTTPException(status_code=500, detail="No se pudo capturar frame")
    _, buffer = cv2.imencode(".jpg", frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@router.get("/calibrar/frame")
def calibrar_frame():
    """Devuelve frame actual con overlay de plazas y puntos."""
    if not calibracion_web.get("activa"):
        raise HTTPException(status_code=400, detail="Calibración no iniciada")
    cam_index = calibracion_web.get("cam_index", 1)
    cap = _abrir_camara(cam_index)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="No se pudo abrir la cámara")
    configurar_camara(cap)
    ret, frame = cap.read()
    cap.release()
    if not ret:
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

    cam_index = calibracion_web.get("cam_index", 1)
    cap = _abrir_camara(cam_index)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="No se pudo abrir la cámara para foto base")
    configurar_camara(cap)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise HTTPException(status_code=500, detail="No se pudo capturar imagen base")

    cv2.imwrite(BASE_IMAGE_PATH, frame)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"plazas": calibracion_web["plazas"]}, f, indent=2)
    parking_manager.recargar_config()
    calibracion_web["activa"] = False
    return {"status": "ok", "plazas": calibracion_web["plazas"], "mensaje": "Calibración guardada correctamente"}


@router.post("/calibrar/reset")
def calibrar_reset():
    """Reinicia la calibración web."""
    global calibracion_web
    calibracion_web = {
        "plazas": {},
        "puntos_actuales": [],
        "indice_plaza": 1,
        "activa": False
    }
    return {"status": "ok", "mensaje": "Calibración reiniciada"}