# Guion de presentación (10 min + 5 de preguntas)

Reparto sugerido para 3 integrantes (si son 2, la Persona 3 se divide entre ambos).
**Todos deben poder explicar cualquier parte del código.**

| Min | Quién | Tema | Qué mostrar |
|---|---|---|---|
| 0–1.5 | Persona 1 | Problema y dataset | Covertype 581 012 × 54, k = 7; qué es K-Means; dos pasos de Lloyd |
| 1.5–3 | Persona 1 | Versión secuencial y perfilado | `comun/kmeans_base.py` (kernel); asignación = 99.92 % del tiempo → f ≈ 0.9992 |
| 3–5 | Persona 2 | Memoria compartida | `kmeans_numba.py`: `prange`, bloques, acumuladores privados, reducción |
| 5–7 | Persona 3 | Memoria distribuida | `kmeans_procesos.py`: Scatter, Bcast, Reduce, Gather; costo de preparación |
| 7–9 | Persona 2 | Resultados | Gráficas de tiempo, speedup vs. ideal, eficiencia; tabla de correctitud |
| 9–10 | Persona 3 | Interpretación | Amdahl (f perfilada vs. f ajustada), Karp-Flatt, turbo, SMT, memoria |

## Demo en vivo (≈1 min, dentro del bloque de resultados)

```bash
python -m secuencial.kmeans_secuencial
python -m paralelo_memoria_compartida.kmeans_numba 6
python -m paralelo_memoria_distribuida.kmeans_procesos 6
python -m experimentos.verificar_correctitud
```

## Preguntas probables y respuesta corta

- **¿Por qué no hay condiciones de carrera en la versión de hilos?** Cada hilo escribe en su propio índice `b` de los acumuladores; la suma final la hace un solo hilo después de la barrera del `prange`.
- **¿Por qué los resultados difieren en 1e-12?** La suma en punto flotante no es asociativa; en paralelo se suma en otro orden.
- **¿Por qué no se paraleliza la actualización de centroides?** Son 378 operaciones; paralelizarlas costaría más que hacerlas.
- **¿Por qué el speedup con 12 no es 12?** Sólo hay 6 núcleos físicos (SMT da ×1.58, no ×2), baja el turbo con todos los núcleos activos y se acerca al límite de ancho de banda de memoria.
- **¿Qué dice Amdahl?** Con f perfilada 0.9992 se esperaría ~11.9×; la f ajustada (0.935) es menor porque incluye sobrecarga de hardware; Karp-Flatt constante (~0.06) indica que no es código serial.
- **¿Por qué la distribuida no gana de extremo a extremo?** Arrancar procesos y copiar 251 MB cuesta 2.3–4.2 s; con p = 6 se necesitan ~31 iteraciones para amortizarlo.
- **¿Por qué no usaron mpi4py?** En Windows requiere MS-MPI; se reprodujo el mismo patrón (Scatter/Bcast/Reduce) con `multiprocessing.Pipe`, que también es memoria distribuida (procesos sin memoria compartida que se comunican por mensajes).
- **¿Cómo sabemos que el balance de carga es bueno?** Cada punto cuesta exactamente k·d operaciones y los bloques tienen el mismo tamaño (diferencia máxima de 1 punto).
