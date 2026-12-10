import cv2
import json
import os
import threading
import time
import numpy as np
from app.services.parking_manager import parking_manager, CONFIG_PATH

BASE_IMAGE_PATH = "data/plano_vacio.jpg"


def configurar_camara(cap):
    """Configura la cámara para MJPG 1280x720 y zoom 100%."""
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_ZOOM, 100)


def _abrir_camara(cam_index: int):
    """Abre la cámara con CAP_DSHOW en Windows para mejor compatibilidad."""
    if os.name == "nt":
        return cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(cam_index)


class ParkingVisionWorker:
    def __init__(self, cam_index: int = 1, umbral_ocupacion: float = 0.25):
        self.cam_index = cam_index
        self.umbral_ocupacion = umbral_ocupacion
        self.running = False
        self.thread = None
        self.ultimo_frame_anotado = None

    def iniciar(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def detener(self):
        self.running = False

    def _loop(self):
        if not os.path.exists(CONFIG_PATH) or not os.path.exists(BASE_IMAGE_PATH):
            print("[ParkingVision] Falta calibración (plazas_config.json o plano_vacio.jpg).")
            self.running = False
            return

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        img_base = cv2.imread(BASE_IMAGE_PATH)
        if img_base is None:
            print(f"[ParkingVision] No se pudo leer {BASE_IMAGE_PATH}")
            self.running = False
            return

        gray_base = cv2.GaussianBlur(cv2.cvtColor(img_base, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        poligonos = {pid: np.array(pts, np.int32) for pid, pts in config["plazas"].items()}

        cap = _abrir_camara(self.cam_index)
        if not cap.isOpened():
            print(f"[ParkingVision] No se pudo abrir la cámara índice {self.cam_index}")
            self.running = False
            return

        configurar_camara(cap)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.2)
                continue

            gray_actual = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
            diff = cv2.absdiff(gray_base, gray_actual)
            _, thresh = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)

            detecciones = {}
            for pid, poly in poligonos.items():
                mask = np.zeros(thresh.shape, dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                area = max(cv2.countNonZero(mask), 1)
                cambios = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
                detecciones[pid] = (cambios / area) > self.umbral_ocupacion

            parking_manager.actualizar_desde_camara(detecciones)

            vista = frame.copy()
            for pid, poly in poligonos.items():
                info = parking_manager.plazas.get(pid, {})
                estado = info.get("estado", "LIBRE")
                patente = info.get("patente_asignada")
                color = (0, 255, 0) if estado == "LIBRE" else (0, 255, 255) if estado == "ASIGNADO" else (0, 0, 255)
                cv2.polylines(vista, [poly], True, color, 2)
                texto = f"{pid}: {estado}" + (f" [{patente}]" if patente else "")
                cv2.putText(vista, texto, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            self.ultimo_frame_anotado = vista
            time.sleep(0.15)

        cap.release()


def calibrar_interactivo(cam_index: int = 1):
    os.makedirs("data", exist_ok=True)
    plazas = {}
    puntos = []
    idx = 1

    def on_mouse(event, x, y, flags, param):
        nonlocal puntos, idx
        if event == cv2.EVENT_LBUTTONDOWN:
            puntos.append([x, y])
            if len(puntos) == 4:
                plazas[f"P{idx}"] = puntos.copy()
                print(f"Plaza P{idx} registrada: {puntos}")
                puntos.clear()
                idx += 1

    cap = _abrir_camara(cam_index)
    if not cap.isOpened():
        print(f"[Calibración] No se pudo abrir la cámara índice {cam_index}")
        return

    configurar_camara(cap)

    cv2.namedWindow("Calibrar Estacionamiento")
    cv2.setMouseCallback("Calibrar Estacionamiento", on_mouse)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        vista = frame.copy()
        for pid, pts in plazas.items():
            cv2.polylines(vista, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
            cv2.putText(vista, pid, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for pt in puntos:
            cv2.circle(vista, tuple(pt), 5, (0, 255, 255), -1)

        cv2.imshow("Calibrar Estacionamiento", vista)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            plazas.clear()
            puntos.clear()
            idx = 1
        elif key == ord("s"):
            cv2.imwrite(BASE_IMAGE_PATH, frame)
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump({"plazas": plazas}, f, indent=2)
            parking_manager.recargar_config()
            print("Calibración guardada correctamente.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    calibrar_interactivo(cam_index=1)