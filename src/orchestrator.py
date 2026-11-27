import json
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from .ai_analyzer import generate_access_report

app = FastAPI(
    title="AccessControl-IA Orchestrator",
    version="1.0.0",
    description="Sistema de control de ingreso inteligente - Garita"
)

# Habilitar CORS para permitir peticiones desde la interfaz web o Live Server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cargar base de datos de patentes al inicio
DB_PATH = Path(__file__).parent.parent / "database.json"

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

@app.get("/api/v1/access/check", response_model=AccessResponse)
async def check_access(identifier: str = Query(..., description="Patente o DNI del vehículo")):
    """
    Endpoint para verificar el acceso de vehículos por patente o DNI.
    """
    clean_id = identifier.strip().upper()
    record = DATABASE.get(clean_id)
    
    if record and record.get("status") == "authorized":
        status = "success"
        message = "Acceso autorizado. Vehículo registrado en sistema."
        mode = "fast-track"
        details = {"name": record.get("name", "Titular / Autorizado")}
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
        "ai_report": ai_report
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("orchestrator.py", host="127.0.0.1", port=8000, reload=True)