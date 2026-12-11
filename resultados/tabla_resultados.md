# Resultados de rendimiento

Repeticiones por configuración: 5. Tiempos en segundos (media ± desviación estándar muestral) de 30 iteraciones de K-Means sobre Covertype (581 012 × 54, k = 7).

**Línea base secuencial:** T₁ = 4.311 ± 0.039 s

**Fracción paralelizable medida con perfilado** (tiempo del paso de asignación / tiempo total en la versión secuencial): f ≈ 0.9992

| Versión | p | Tiempo cómputo (s) | Preparación (s) | Speedup | Eficiencia | f Amdahl (despejada) | Karp-Flatt | Speedup incl. preparación |
|---|---|---|---|---|---|---|---|---|
| Memoria compartida (Numba, hilos) | 1 | 4.345 ± 0.036 | 0.000 | 0.99 | 0.99 | — | — | 0.99 |
| Memoria compartida (Numba, hilos) | 2 | 2.271 ± 0.064 | 0.000 | 1.90 | 0.95 | 0.947 | 0.053 | 1.90 |
| Memoria compartida (Numba, hilos) | 4 | 1.320 ± 0.034 | 0.000 | 3.27 | 0.82 | 0.925 | 0.075 | 3.27 |
| Memoria compartida (Numba, hilos) | 6 | 0.961 ± 0.009 | 0.000 | 4.49 | 0.75 | 0.932 | 0.068 | 4.49 |
| Memoria compartida (Numba, hilos) | 8 | 0.770 ± 0.007 | 0.000 | 5.60 | 0.70 | 0.939 | 0.061 | 5.60 |
| Memoria compartida (Numba, hilos) | 12 | 0.609 ± 0.018 | 0.000 | 7.08 | 0.59 | 0.937 | 0.063 | 7.08 |
| Memoria distribuida (procesos) | 1 | 4.452 ± 0.261 | 2.341 | 0.97 | 0.97 | — | — | 0.63 |
| Memoria distribuida (procesos) | 2 | 2.243 ± 0.024 | 2.397 | 1.92 | 0.96 | 0.960 | 0.040 | 0.93 |
| Memoria distribuida (procesos) | 4 | 1.288 ± 0.018 | 2.717 | 3.35 | 0.84 | 0.935 | 0.065 | 1.08 |
| Memoria distribuida (procesos) | 6 | 0.907 ± 0.008 | 3.473 | 4.75 | 0.79 | 0.948 | 0.052 | 0.98 |
| Memoria distribuida (procesos) | 8 | 0.722 ± 0.009 | 3.266 | 5.97 | 0.75 | 0.952 | 0.048 | 1.08 |
| Memoria distribuida (procesos) | 12 | 0.624 ± 0.071 | 4.236 | 6.91 | 0.58 | 0.933 | 0.067 | 0.89 |

**Fracción paralela f ajustada (mínimos cuadrados, Ley de Amdahl):**

- Memoria compartida (Numba, hilos): f = 0.9350  →  speedup máximo teórico 1/(1−f) = 15.4
- Memoria distribuida (procesos): f = 0.9434  →  speedup máximo teórico 1/(1−f) = 17.7
