# K-Means paralelo desde cero (Proyecto P1)

**Materia:** Cómputo de Alto Rendimiento · Ingeniería en Datos e Inteligencia Artificial, 7.º cuatrimestre
**Tipo:** Evidencia de producto — Proyecto de programación paralela
**Alumno:** Quevedo Barrios Axel Miguel (trabajo individual)

Implementación del algoritmo K-Means (Lloyd) en tres versiones — **secuencial**,
**paralela en memoria compartida** (hilos con Numba `prange`) y **paralela en memoria
distribuida** (procesos con paso de mensajes, patrón Scatter/Bcast/Reduce de MPI) —
aplicada a un problema real: segmentar 581 012 parcelas forestales del dataset
**Covertype** (54 variables, k = 7).

> El análisis completo (resultados, Amdahl, cuellos de botella y declaración de uso
> de IA) está en **[REPORTE.md](REPORTE.md)**.

## Resultados clave

| Versión | p = 1 | p = 6 (núcleos físicos) | p = 12 (hilos lógicos) |
|---|---|---|---|
| Secuencial | 4.31 s | — | — |
| Memoria compartida (Numba) | 4.35 s | 0.96 s (**4.5×**) | 0.61 s (**7.1×**) |
| Memoria distribuida (procesos) | 4.45 s | 0.91 s (**4.8×**) | 0.62 s (**6.9×**) |

Todas las versiones producen los mismos centroides (diferencia máxima ~5·10⁻¹²) y
las mismas etiquetas (100 %). También coinciden con `sklearn.cluster.KMeans`.

![Speedup](resultados/speedup_real_vs_ideal.png)

## Estructura del repositorio

```
├── comun/                          # Código compartido
│   ├── kmeans_base.py              #   kernel de asignación (Numba), actualización, inicialización
│   └── datos.py                    #   descarga y estandarización de Covertype
├── secuencial/
│   └── kmeans_secuencial.py        # Versión base (1 hilo)
├── paralelo_memoria_compartida/
│   └── kmeans_numba.py             # Hilos con Numba prange + acumuladores privados + reducción
├── paralelo_memoria_distribuida/
│   └── kmeans_procesos.py          # Procesos + Pipes: Scatter / Bcast / Reduce / Gather
├── experimentos/
│   ├── verificar_correctitud.py    # Compara todas las versiones (y sklearn)
│   ├── ejecutar_experimentos.py    # p = 1, 2, 4, 6, 8, 12 × 5 repeticiones
│   ├── analizar_resultados.py      # Speedup, eficiencia, Amdahl, Karp-Flatt, gráficas
│   ├── especificaciones_equipo.py  # Registra CPU, núcleos, RAM, versiones
│   └── ejecutar_todo.py            # Corre todo lo anterior en orden
├── resultados/                     # CSV, tablas .md, gráficas .png y log de ejecución
├── REPORTE.md                      # Reporte técnico y análisis
├── PRESENTACION.md                 # Guion de la presentación (10 min) y reparto
├── requirements.txt
└── Dockerfile
```

## Cómo ejecutar

Requisitos: Python 3.11 (probado en Windows 11; funciona igual en Linux/macOS).
**No** se necesita instalar MPI: la versión distribuida usa `multiprocessing`.

```bash
# 1) Entorno e instalación
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

# 2) Todo el flujo (descarga datos ~11 MB, verifica, mide y grafica; ~5 min)
python -m experimentos.ejecutar_todo
```

Todos los comandos se ejecutan desde la raíz del repositorio (usan `python -m`).

Pasos por separado:

```bash
python -m secuencial.kmeans_secuencial                 # versión base
python -m paralelo_memoria_compartida.kmeans_numba 6   # 6 hilos
python -m paralelo_memoria_distribuida.kmeans_procesos 6   # 6 procesos
python -m experimentos.verificar_correctitud
python -m experimentos.ejecutar_experimentos --repeticiones 5 --p 1 2 4 6 8 12
python -m experimentos.analizar_resultados
```

Con Docker:

```bash
docker build -t kmeans-paralelo .
docker run --rm -v "$(pwd)/resultados:/app/resultados" kmeans-paralelo
```

**Recomendación para medir:** cerrar otros programas y conectar la laptop a la
corriente (el modo batería baja la frecuencia del CPU).

## Equipo de cómputo usado

| Componente | Valor |
|---|---|
| CPU | AMD Ryzen 5 4600H (Zen 2), 3.0 GHz base |
| Núcleos | 6 físicos / 12 hilos lógicos (SMT) |
| RAM | 16 GB (15.4 GiB utilizables) |
| GPU | No se usó |
| SO / Python | Windows 11 · Python 3.11.9 · NumPy 2.2.6 · Numba 0.61.2 |

Detalle en [resultados/especificaciones_equipo.md](resultados/especificaciones_equipo.md).
