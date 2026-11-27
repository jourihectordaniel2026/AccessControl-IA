import os
import httpx
from typing import Optional

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "3.0"))

FALLBACK_REPORTS = {
    "success": "Acceso autorizado. El vehículo está registrado y vigente en el sistema. No se detectan anomalías.",
    "denied": "Acceso denegado. El vehículo tiene una restricción activa en el sistema. Contactar a seguridad para más detalles.",
    "warning": "Vehículo no registrado en la base de datos principal. Se recomienda verificación manual de documentación en garita.",
}


async def generate_access_report(
    identifier: str,
    record: Optional[dict],
    access_status: str
) -> str:
    """
    Genera un reporte de acceso usando LLM si hay API key, sino usa fallback determinista.
    Nunca bloquea el flujo principal: timeout corto y manejo de errores silencioso.
    """
    if not LLM_API_KEY:
        return FALLBACK_REPORTS.get(access_status, FALLBACK_REPORTS["warning"])

    prompt = _build_prompt(identifier, record, access_status)

    try:
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
            response = await client.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": "Sos un asistente de seguridad para control de acceso vehicular. Genera reportes breves, profesionales y en español."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 150,
                    "temperature": 0.3,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
    except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError, KeyError, ValueError):
        return FALLBACK_REPORTS.get(access_status, FALLBACK_REPORTS["warning"])


def _build_prompt(identifier: str, record: Optional[dict], access_status: str) -> str:
    status_text = {
        "success": "AUTORIZADO",
        "denied": "DENEGADO",
        "warning": "SIN REGISTRO / INCIDENCIA",
    }.get(access_status, "DESCONOCIDO")

    record_info = ""
    if record:
        record_info = f"\nRegistro en BD: {record.get('name', 'N/A')} (estado: {record.get('status', 'N/A')})"

    return (
        f"Genera un reporte breve (máx 2 líneas) para el operador de garita:\n"
        f"Identificador: {identifier}\n"
        f"Resultado: {status_text}{record_info}\n"
        f"Contexto: Control de acceso estacionamiento inteligente."
    )