import cv2
import json
import os
import threading
import time
from typing import Optional
import numpy as np
from app.services.parking_manager import parking_manager, CONFIG_PATH

BASE_IMAGE_PATH = "data/plano_vacio.jpg"


def configurar_camara(cap):
    """Configura la cámara para MJPG 1280x720 y zoom 100%.
    Cada cap.set() se protege con try/except porque algunos drivers
    en Windows (CAP_DSHOW) lanzan excepción C++ si no soportan la propiedad.
    """
    # Intentar configurar FourCC MJPG
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    except Exception:
        pass
    
    # Intentar configurar resolución 1280x720
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    except Exception:
        pass
    
    # Intentar configurar zoom
    try:
        cap.set(cv2.CAP_PROP_ZOOM, 100)
    except Exception:
        pass


def _abrir_camara(cam_index: int):
    """Abre la cámara con CAP_DSHOW en Windows para mejor compatibilidad."""
    if os.name == "nt":
        return cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(cam_index)


def _abrir_camara_con_fallback(cam_index: int = 1):
    """
    Intenta abrir una cámara probando cascada de backends e índices.
    
    Backends probados en orden (Windows): CAP_DSHOW, CAP_MSMF, CAP_ANY
    Si falla el índice solicitado, prueba índices 0, 1, 2.
    
    Returns:
        tuple: (cap, backend_usado, indice_real) o (None, None, None) si falla todo
    """
    backends = []
    if os.name == "nt":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    
    # Índices a probar: primero el solicitado, luego 0, 1, 2 (sin duplicados)
    indices_a_probar = [cam_index]
    for idx in [0, 1, 2]:
        if idx not in indices_a_probar:
            indices_a_probar.append(idx)
    
    for idx in indices_a_probar:
        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    # Verificar que realmente se puede leer un frame
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        backend_name = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF", cv2.CAP_ANY: "ANY"}.get(backend, str(backend))
                        print(f"[Camera] Abierta exitosamente: índice={idx}, backend={backend_name}")
                        return cap, backend, idx
                if cap is not None:
                    cap.release()
            except Exception as e:
                print(f"[Camera] Error abriendo índice={idx}, backend={backend}: {e}")
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

    print(f"[Camera] No se pudo abrir ninguna cámara (probados índices: {indices_a_probar}, backends: {backends})")
    return None, None, None


def listar_camaras_disponibles(max_indices: int = 5) -> list:
    """Escanea índices de cámara disponibles en el servidor usando OpenCV."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    backend_names = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF", cv2.CAP_ANY: "ANY"}
    camaras = []

    for idx in range(max_indices):
        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.shape[0] > 0 and frame.shape[1] > 0:
                        h, w = frame.shape[:2]
                        camaras.append({
                            "index": idx,
                            "backend": backend_names.get(backend, str(backend)),
                            "width": int(w),
                            "height": int(h),
                            "label": f"Servidor Cam {idx} ({w}x{h} - {backend_names.get(backend, str(backend))})"
                        })
                        break
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    return camaras


class ParkingVisionWorker:
    def __init__(self, cam_index: int = 1, umbral_ocupacion: float = 0.25):
        self.cam_index = cam_index
        self.umbral_ocupacion = umbral_ocupacion
        self.running = False
        self.thread = None
        self.ultimo_frame_anotado = None
        self._lock = threading.Lock()
        self._base_shape = None
        self._gray_base = None
        self._poligonos = {}

    def recargar_calibracion(self) -> bool:
        """Carga o recarga plano_vacio.jpg y plazas_config.json en memoria."""
        if not os.path.exists(CONFIG_PATH) or not os.path.exists(BASE_IMAGE_PATH):
            with self._lock:
                self._base_shape = None
                self._gray_base = None
                self._poligonos = {}
            return False

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        img_base = cv2.imread(BASE_IMAGE_PATH)
        if img_base is None:
            return False

        gray_base = cv2.GaussianBlur(cv2.cvtColor(img_base, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        poligonos = {pid: np.array(pts, np.int32) for pid, pts in config.get("plazas", {}).items()}
        with self._lock:
            self._base_shape = img_base.shape[:2]
            self._gray_base = gray_base
            self._poligonos = poligonos
        return bool(poligonos)

    def procesar_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Procesa un frame BGR contra la calibración actual, actualiza parking_manager y devuelve frame anotado."""
        if frame is None:
            return None

        with self._lock:
            gray_base = self._gray_base
            base_shape = self._base_shape
            poligonos = dict(self._poligonos)

        if gray_base is None or not poligonos:
            if not self.recargar_calibracion():
                return None
            with self._lock:
                gray_base = self._gray_base
                base_shape = self._base_shape
                poligonos = dict(self._poligonos)

        # Ajustar tamaño si el frame entrante difiere de la resolución base calibrada
        if base_shape is not None and frame.shape[:2] != base_shape:
            frame = cv2.resize(frame, (base_shape[1], base_shape[0]))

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
        return vista

    def iniciar(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def detener(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        self.thread = None

    def _loop(self):
        if not self.recargar_calibracion():
            print("[ParkingVision] Falta calibración (plazas_config.json o plano_vacio.jpg).")
            self.running = False
            return

        cap, backend_usado, idx_real = _abrir_camara_con_fallback(self.cam_index)
        if cap is None:
            print(f"[ParkingVision] No se pudo abrir ninguna cámara (índice solicitado: {self.cam_index})")
            self.running = False
            return

        print(f"[ParkingVision] Cámara activa: índice={idx_real}, backend={backend_usado}")
        self.cam_index = idx_real  # Actualizar al índice real que funcionó

        configurar_camara(cap)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.2)
                continue

            self.procesar_frame(frame)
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

    cap, backend_usado, idx_real = _abrir_camara_con_fallback(cam_index)
    if cap is None:
        print(f"[Calibración] No se pudo abrir ninguna cámara (índice solicitado: {cam_index})")
        return
    
    print(f"[Calibración] Cámara activa: índice={idx_real}, backend={backend_usado}")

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