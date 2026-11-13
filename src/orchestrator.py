from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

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
    
    # Lógica de prueba / validación (puedes adaptarla a tu OCR o base de datos local)
    if clean_id in ["ABC-123", "PATENTE123", "Héctor"]:
        return {
            "status": "success",
            "message": "Acceso autorizado. Vehículo registrado en sistema.",
            "mode": "fast-track",
            "details": {
                "name": "Héctor Jouri (Titular / Autorizado)"
            }
        }
    else:
        return {
            "status": "warning",
            "message": "Vehículo no registrado en la base de datos principal.",
            "mode": "ai-agent",
            "details": {
                "name": "Visitante / Sin registrar"
            },
            "ai_report": f"El sistema de la cámara no encontró coincidencias exactas para '{identifier}'. Se requiere autorización manual en garita."
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("orchestrator.py", host="127.0.0.1", port=8000, reload=True)