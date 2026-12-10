from datetime import datetime
from typing import Dict, List, Optional
import json
import os

CONFIG_PATH = "data/plazas_config.json"
EVENTS_LOG_PATH = "data/parking_events.json"


class ParkingManager:
    def __init__(self):
        os.makedirs("data", exist_ok=True)
        self.plazas: Dict[str, dict] = {}
        self.eventos: List[dict] = []
        self._cargar_configuracion()

    def _cargar_configuracion(self):
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                for pid, poligono in data.get("plazas", {}).items():
                    self.plazas[pid] = {
                        "id": pid,
                        "poligono": poligono,
                        "estado": "LIBRE",
                        "patente_asignada": None,
                        "patente_actual": None,
                        "timestamp_cambio": None,
                    }

    def recargar_config(self):
        self.plazas.clear()
        self._cargar_configuracion()

    def registrar_evento(self, tipo: str, patente: Optional[str], plaza_id: str, detalle: str = "") -> dict:
        evento = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "tipo": tipo,
            "patente": patente,
            "plaza_id": plaza_id,
            "detalle": detalle,
        }
        self.eventos.append(evento)
        with open(EVENTS_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(self.eventos, f, indent=2, ensure_ascii=False)
        return evento

    def asignar_plaza(self, patente: str) -> dict:
        for pid, info in self.plazas.items():
            if info["patente_asignada"] == patente and info["estado"] in ("ASIGNADO", "OCUPADO"):
                return {
                    "ok": True,
                    "plaza_asignada": pid,
                    "mensaje": f"Patente {patente} ya tiene asignada la plaza {pid}",
                }

        for pid, info in self.plazas.items():
            if info["estado"] == "LIBRE":
                info["estado"] = "ASIGNADO"
                info["patente_asignada"] = patente
                info["timestamp_cambio"] = datetime.now().isoformat(timespec="seconds")
                self.registrar_evento(
                    tipo="ASIGNACION_INGRESO",
                    patente=patente,
                    plaza_id=pid,
                    detalle=f"Plaza {pid} asignada al ingresar {patente}",
                )
                return {
                    "ok": True,
                    "plaza_asignada": pid,
                    "mensaje": f"Bienvenido {patente} — Diríjase a la plaza {pid}",
                }

        self.registrar_evento(
            tipo="RECHAZO_SIN_LUGAR",
            patente=patente,
            plaza_id="NONE",
            detalle="Ingreso sin plazas disponibles",
        )
        return {
            "ok": False,
            "plaza_asignada": None,
            "mensaje": "ESTACIONAMIENTO COMPLETO — Sin plazas disponibles",
        }

    def actualizar_desde_camara(self, detecciones: Dict[str, bool]):
        for pid, ocupada in detecciones.items():
            if pid not in self.plazas:
                continue
            info = self.plazas[pid]
            estado_anterior = info["estado"]

            if ocupada and estado_anterior != "OCUPADO":
                patente = info["patente_asignada"]
                info["estado"] = "OCUPADO"
                info["patente_actual"] = patente
                info["timestamp_cambio"] = datetime.now().isoformat(timespec="seconds")

                if patente:
                    self.registrar_evento(
                        tipo="OCUPACION_CONFIRMADA",
                        patente=patente,
                        plaza_id=pid,
                        detalle=f"Vehículo {patente} estacionó correctamente en {pid}",
                    )
                else:
                    self.registrar_evento(
                        tipo="ALERTA_PLAZA_NO_ASIGNADA",
                        patente="DESCONOCIDA",
                        plaza_id=pid,
                        detalle=f"Plaza {pid} ocupada sin asignación previa desde acceso",
                    )

            elif not ocupada and estado_anterior == "OCUPADO":
                patente_saliente = info["patente_actual"] or info["patente_asignada"]
                info["estado"] = "LIBRE"
                info["patente_asignada"] = None
                info["patente_actual"] = None
                info["timestamp_cambio"] = datetime.now().isoformat(timespec="seconds")
                self.registrar_evento(
                    tipo="LIBERACION_PLAZA",
                    patente=patente_saliente,
                    plaza_id=pid,
                    detalle=f"Plaza {pid} liberada",
                )

    def obtener_estado(self) -> dict:
        total = len(self.plazas)
        libres = sum(1 for p in self.plazas.values() if p["estado"] == "LIBRE")
        asignadas = sum(1 for p in self.plazas.values() if p["estado"] == "ASIGNADO")
        ocupadas = sum(1 for p in self.plazas.values() if p["estado"] == "OCUPADO")
        return {
            "resumen": {
                "total": total,
                "libres": libres,
                "asignadas": asignadas,
                "ocupadas": ocupadas,
            },
            "plazas": [
                {k: v for k, v in p.items() if k != "poligono"}
                for p in self.plazas.values()
            ],
        }

    def obtener_reporte(self) -> dict:
        alertas = [e for e in self.eventos if e["tipo"] == "ALERTA_PLAZA_NO_ASIGNADA"]
        return {
            "total_eventos": len(self.eventos),
            "alertas_ocupacion_indebida": len(alertas),
            "ultimos_eventos": self.eventos[-30:],
        }


parking_manager = ParkingManager()