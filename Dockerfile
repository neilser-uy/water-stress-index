FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Instala dependencias del sistema necesarias para compilación y geospatial libs
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential \
       gcc \
       gdal-bin libgdal-dev \
       curl \
    && rm -rf /var/lib/apt/lists/*

# Copia Pipfile para instalar dependencias con pipenv (si usas Pipfile)
COPY Pipfile Pipfile.lock /app/

# Instala pipenv y las dependencias en el entorno del sistema
RUN pip install --upgrade pip pipenv \
    && pipenv install --deploy --system --ignore-pipfile

# Copia el resto del proyecto
COPY . /app

# No incluyas la clave de servicio dentro de la imagen; móntala en runtime
# Crear usuario no-root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Comando por defecto: ejecutar la inferencia (puedes sobreescribir al ejecutar)
CMD ["python", "src/inference/v1_realtime_inference.py"]
