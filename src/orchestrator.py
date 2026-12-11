import json
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from .ai_analyzer import generate_access_report
from app.routers import parking

app = FastAPI(
    title="AccessControl-IA Orchestrator",
    version="1.0.0",
    description="Sistema de control de ingreso inteligente - Garita"
)

# Incluir router de estacionamiento inteligente
app.include_router(parking.router)

# Habilitar CORS para permitir peticiones desde la interfaz web o Live Server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Parking-Total", "X-Parking-Libres", "X-Parking-Asignadas", "X-Parking-Ocupadas"],
)


@app.middleware("http")
async def add_permissions_policy_header(request, call_next):
    """Permite explícitamente el acceso a cámara en el mismo origen."""
    response = await call_next(request)
    response.headers.setdefault("Permissions-Policy", "camera=(self)")
    return response

# Servir index.html en la raíz
PROJECT_ROOT = Path(__file__).resolve().parent.parent

@app.get("/")
async def root():
    """Sirve la interfaz web principal."""
    index_path = PROJECT_ROOT / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Interfaz web no encontrada", "docs": "/docs"}

# Cargar base de datos de patentes al inicio
DB_PATH = PROJECT_ROOT / "database.json"

def load_database() -> dict:
    """Carga la base de datos de patentes desde database.json."""
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

DATABASE = load_database()

class AccessResponse(BaseModel):
    status: str
    message: str
    mode: str
    details: dict
    ai_report: Optional[str] = None
    plaza_asignada: Optional[str] = None
    mensaje_parking: Optional[str] = None

@app.get("/api/v1/access/check", response_model=AccessResponse)
async def check_access(identifier: str = Query(..., description="Patente o DNI del vehículo")):
    """
    Endpoint para verificar el acceso de vehículos por patente o DNI.
    """
    clean_id = identifier.strip().upper()
    record = DATABASE.get(clean_id)
    
    plaza_asignada = None
    mensaje_parking = None

    if record and record.get("status") == "authorized":
        status = "success"
        message = "Acceso autorizado. Vehículo registrado en sistema."
        mode = "fast-track"
        details = {"name": record.get("name", "Titular / Autorizado")}
        # Asignar plaza de estacionamiento automáticamente
        from app.services.parking_manager import parking_manager
        resultado_parking = parking_manager.asignar_plaza(clean_id)
        plaza_asignada = resultado_parking.get("plaza_asignada")
        mensaje_parking = resultado_parking.get("mensaje")
    elif record and record.get("status") == "denied":
        status = "denied"
        message = "Acceso denegado. Vehículo con restricción en el sistema."
        mode = "fast-track"
        details = {"name": record.get("name", "Acceso Restringido")}
    else:
        status = "warning"
        message = "Vehículo no registrado en la base de datos principal."
        mode = "ai-agent"
        details = {"name": "Visitante / Sin registrar"}
        record = None

    ai_report = await generate_access_report(clean_id, record, status)

    return {
        "status": status,
        "message": message,
        "mode": mode,
        "details": details,
        "ai_report": ai_report,
        "plaza_asignada": plaza_asignada,
        "mensaje_parking": mensaje_parking
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("orchestrator.py", host="127.0.0.1", port=8000, reload=True)