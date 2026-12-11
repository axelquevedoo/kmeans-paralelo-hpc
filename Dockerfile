# Imagen reproducible del proyecto K-Means paralelo.
# Construir:  docker build -t kmeans-paralelo .
# Ejecutar:   docker run --rm -v "$(pwd)/resultados:/app/resultados" kmeans-paralelo
# (Dentro del contenedor el dataset se descarga la primera vez.)
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Evita que NumPy/BLAS lance hilos propios y contamine las mediciones
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8

CMD ["python", "-m", "experimentos.ejecutar_todo"]
