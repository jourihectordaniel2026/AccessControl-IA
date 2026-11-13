from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Inicializamos la aplicación FastAPI
app = FastAPI(
    title="AccessControl-IA Orchestrator", 
    version="1.0.0",
    description="Sistema de control de ingreso inteligente - Separación de flujos deterministas e IA"
)

# Definimos el esquema de entrada estricto (Pydantic)
class AccessRequest(BaseModel):
    identifier: str  # Puede ser Patente (ej: ABC-123) o DNI
    request_type: str = "validate" # Tipo de petición por defecto

# ==========================================
# SKILL 1: WORKFLOW DETERMINISTA (Base de Datos)
# ==========================================
async def run_deterministic_db_check(identifier: str):
    """
    Simula una consulta rápida y directa a la base de datos local.
    Es un workflow determinista: no gasta tokens de IA y responde al instante.
    """
    database = {
        "ABC-123": {"status": "authorized", "name": "Proveedor Logístico S.A."},
        "DEF-456": {"status": "authorized", "name": "Personal Autorizado"},
        "XYZ-999": {"status": "denied", "name": "Acceso Restringido"}
    }
    
    # Buscamos en nuestra base de datos simulada
    if identifier in database:
        return {"source": "workflow_deterministic", "data": database[identifier]}
    
    # Si no se encuentra, se marca como desconocido
    return {"source": "workflow_deterministic", "data": {"status": "unknown", "name": "Vehículo / Persona No Registrada"}}

# ==========================================
# SKILL 3: MÓDULO DE IA (Reportes y Alertas)
# ==========================================
async def run_ai_reporter(identifier: str, db_result: dict):
    """
    Módulo de IA condicional. Solo se activa cuando hay anomalías o accesos denegados.
    Redacta un reporte formal y humano para el personal de seguridad.
    """
    status = db_result.get("status")
    name = db_result.get("name")
    
    # Aquí se conectaría con la API de Gemini o un LLM local. 
    # Simulamos la respuesta generada por la IA de forma inteligente:
    ai_response = (
        f"🚨 ALERTA DE SEGURIDAD SISTEMA IA: Se detectó una incidencia con el identificador '{identifier}' "
        f"({name}). El estado actual es '{status}'. Se requiere la intervención y revisión "
        f"manual del operador de garita de forma inmediata."
    )
    
    return {
        "source": "ai_agent_module", 
        "report": ai_response
    }

# ==========================================
# ENDPOINT PRINCIPAL DEL ORQUESTADOR
# ==========================================
@app.post("/api/v1/access/check")
async def process_access(payload: AccessRequest):
    """
    Endpoint central que recibe las peticiones, ejecuta primero el filtro rápido 
    y decide si deriva al agente de IA o libera el paso de inmediato.
    """
    try:
        # PASO 1: Ejecutar el workflow determinista (Ahorro de recursos y velocidad)
        db_result = await run_deterministic_db_check(payload.identifier)
        status = db_result["data"]["status"]
        
        # PASO 2: Evaluación y enrutamiento inteligente del Orquestador
        if status == "authorized":
            # Si está autorizado, cortamos el flujo acá. Rápido, seguro y sin gastar IA.
            return {
                "status": "success",
                "mode": "deterministic_workflow",
                "message": "Acceso autorizado con éxito.",
                "details": db_result["data"]
            }
        
        # Si el acceso está denegado o es desconocido, escalamos al Agente de IA (Skill 3)
        ai_evaluation = await run_ai_reporter(payload.identifier, db_result["data"])
        
        return {
            "status": "warning",
            "mode": "ai_augmented_workflow",
            "message": "Incidencia detectada. El orquestador derivó el caso al módulo de IA.",
            "details": db_result["data"],
            "ai_report": ai_evaluation["report"]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en el orquestador: {str(e)}")

# Ruta de bienvenida para verificar que la API responde
@app.get("/")
async def root():
    return {
        "project": "AccessControl-IA",
        "status": "online",
        "docs_url": "/docs"
    }