# Usamos una imagen oficial y ligera de Python
FROM python:3.10-slim

# Definimos el directorio de trabajo dentro del contenedor
WORKDIR /app

# Instalamos dependencias del sistema necesarias si hiciera falta
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copiamos e instalamos los requerimientos de Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos todo el código fuente al contenedor
COPY . .

# Exponemos el puerto donde corre FastAPI
EXPOSE 8000

# Comando por defecto para arrancar el orquestador usando Uvicorn
CMD ["uvicorn", "src.orchestrator:app", "--host", "0.0.0.0", "--port", "8000"]