FROM python:3.11-slim

# Directorio de trabajo
WORKDIR /app

# Configuración del entorno
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Instalación de dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Incorporación de componentes
COPY app/ app/
COPY config/ config/
COPY models/ models/

# Puerto del servicio
EXPOSE 8000

# Ejecución de la API
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]