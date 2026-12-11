# Reporte técnico — K-Means paralelo desde cero (P1)

**Materia:** Cómputo de Alto Rendimiento · **Alumno:** Quevedo Barrios Axel Miguel (individual) · **Fecha:** diciembre 2026

## 1. Problema

K-Means agrupa n puntos en k clústeres minimizando la suma de distancias cuadradas a
su centroide (inercia o SSE). Se aplica al dataset real **Covertype** (UCI): 581 012
parcelas forestales de Colorado con 54 variables cartográficas, estandarizadas.
Se usa k = 7 (los 7 tipos de cobertura forestal) y 30 iteraciones fijas para que
todas las versiones realicen exactamente el mismo trabajo.

Costo por iteración: n·k·d = 581 012 × 7 × 54 ≈ 2.2·10⁸ restas-multiplicaciones-sumas,
más la lectura completa de X (≈ 251 MB en float64).

## 2. Análisis de dónde paralelizar

Cada iteración de Lloyd tiene dos pasos:

| Paso | Costo | ¿Paralelizable? |
|---|---|---|
| **Asignación**: cada punto al centroide más cercano + acumular sumas y conteos | O(n·k·d) | Sí: cada punto es independiente; las sumas se combinan con una **reducción** |
| **Actualización**: centroide = suma / conteo | O(k·d) = 378 operaciones | Se deja secuencial (demasiado pequeño) |

Midiendo el tiempo de cada parte en la versión secuencial (perfilado con
`time.perf_counter`), el paso de asignación ocupa el **99.92 %** del tiempo → la
fracción paralelizable "teórica" es **f ≈ 0.9992**.

## 3. Implementaciones

Las tres versiones usan el **mismo kernel** compilado con Numba (código de máquina),
para que la comparación mida sólo el efecto del paralelismo y no la diferencia entre
Python interpretado y compilado.

### 3.1 Secuencial (`secuencial/kmeans_secuencial.py`)
Un hilo recorre los n puntos; es la referencia T₁ de todas las métricas.

### 3.2 Memoria compartida (`paralelo_memoria_compartida/kmeans_numba.py`)
- Modelo: **hilos** que comparten el arreglo X (Numba `parallel=True` + `prange`, equivalente a OpenMP).
- Reparto: **descomposición de datos** en p bloques contiguos del mismo tamaño (reparto estático; el costo por punto es constante, así que la carga queda balanceada).
- Sincronización: cada hilo escribe en **acumuladores privados** `sumas_parc[b]`, `conteos_parc[b]`, `inercia_parc[b]` → no hay condiciones de carrera, ni locks, ni atómicos. Al terminar el `prange` hay una **barrera implícita** y luego se hace la **reducción** (suma de p matrices de 7×54).

### 3.3 Memoria distribuida (`paralelo_memoria_distribuida/kmeans_procesos.py`)
- Modelo: **procesos** independientes, cada uno con su propia memoria; sólo se comunican por **mensajes** (`multiprocessing.Pipe`). Es el patrón de MPI sin requerir instalar MPI en Windows:
  1. **Scatter**: el maestro envía a cada proceso su bloque de X (una sola vez).
  2. Por iteración, **Bcast** de los centroides (7×54 floats ≈ 3 KB) y **Reduce** de las sumas/conteos parciales (≈ 3 KB por proceso).
  3. **Gather** final de las etiquetas.
- Se mide por separado `t_preparacion` (arranque de procesos + Scatter) y `t_computo` (las 30 iteraciones).

## 4. Verificación de correctitud

Archivo completo: [resultados/verificacion_correctitud.md](resultados/verificacion_correctitud.md).

| Versión | Máx. dif. centroides | Dif. relativa inercia | Etiquetas iguales |
|---|---|---|---|
| Compartida p = 2 / 4 / 8 | 1.9e-12 / 4.7e-12 / 3.7e-12 | ≤ 3.3e-14 | 100 % |
| Distribuida p = 2 / 4 / 8 | 1.9e-12 / 4.7e-12 / 3.7e-12 | ≤ 3.3e-14 | 100 % |
| scikit-learn `KMeans(algorithm="lloyd")` | 3.1e-12 | 1.6e-15 | 99.9993 % |

Las diferencias del orden de 10⁻¹² se deben a que, en paralelo, las sumas en punto
flotante se hacen en otro orden (la suma flotante no es asociativa). Contra
scikit-learn difieren 4 de 581 012 etiquetas: puntos prácticamente equidistantes a dos
centroides, porque sklearn calcula la distancia como ‖x‖² − 2x·c + ‖c‖² (otro redondeo).

## 5. Diseño experimental

- p ∈ {1, 2, 4, 6, 8, 12} hilos/procesos; **5 repeticiones** por configuración; se reporta media y desviación estándar muestral.
- Se mide sólo después de compilar el JIT (calentamiento) para no contar la compilación.
- Equipo: AMD Ryzen 5 4600H, **6 núcleos físicos / 12 hilos lógicos**, 16 GB RAM, Windows 11, Python 3.11.9 ([detalle](resultados/especificaciones_equipo.md)).
- Datos crudos: [resultados/mediciones.csv](resultados/mediciones.csv); resumen: [resultados/resumen.csv](resultados/resumen.csv).

## 6. Resultados

T₁ (secuencial) = **4.311 ± 0.039 s**

| Versión | p | Tiempo (s) | Speedup | Eficiencia | f (Amdahl, despejada) | Karp-Flatt e |
|---|---|---|---|---|---|---|
| Compartida | 1 | 4.345 ± 0.036 | 0.99 | 0.99 | — | — |
| Compartida | 2 | 2.271 ± 0.064 | 1.90 | 0.95 | 0.947 | 0.053 |
| Compartida | 4 | 1.320 ± 0.034 | 3.27 | 0.82 | 0.925 | 0.075 |
| Compartida | 6 | 0.961 ± 0.009 | 4.49 | 0.75 | 0.932 | 0.068 |
| Compartida | 8 | 0.770 ± 0.007 | 5.60 | 0.70 | 0.939 | 0.061 |
| Compartida | 12 | 0.609 ± 0.018 | **7.08** | 0.59 | 0.937 | 0.063 |
| Distribuida | 1 | 4.452 ± 0.261 | 0.97 | 0.97 | — | — |
| Distribuida | 2 | 2.243 ± 0.024 | 1.92 | 0.96 | 0.960 | 0.040 |
| Distribuida | 4 | 1.288 ± 0.018 | 3.35 | 0.84 | 0.935 | 0.065 |
| Distribuida | 6 | 0.907 ± 0.008 | 4.75 | 0.79 | 0.948 | 0.052 |
| Distribuida | 8 | 0.722 ± 0.009 | 5.97 | 0.75 | 0.952 | 0.048 |
| Distribuida | 12 | 0.624 ± 0.071 | **6.91** | 0.58 | 0.933 | 0.067 |

Fórmulas: S(p) = T₁ / T(p); E(p) = S(p) / p; Amdahl S(p) = 1 / ((1 − f) + f/p),
de donde f = (1 − 1/S) / (1 − 1/p); Karp-Flatt e = (1/S − 1/p) / (1 − 1/p).

**f ajustada por mínimos cuadrados** (1/S = (1 − f) + f/p con todos los p > 1):
compartida **f = 0.935** (S máx. teórico 15.4×); distribuida **f = 0.943** (17.7×).

Preparación de la versión distribuida (arranque + reparto de datos):

| p | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| Preparación (s) | 2.34 | 2.40 | 2.72 | 3.47 | 3.27 | 4.24 |
| Speedup incluyendo preparación | 0.63 | 0.93 | 1.08 | 0.98 | 1.08 | 0.89 |

### Gráficas

| | |
|---|---|
| ![Tiempo](resultados/tiempo_vs_nucleos.png) | ![Speedup](resultados/speedup_real_vs_ideal.png) |
| ![Eficiencia](resultados/eficiencia.png) | ![Sobrecarga](resultados/sobrecarga_distribuida.png) |

## 7. Interpretación: ¿por qué no escala linealmente?

**1. El código secuencial NO es el límite.** Por perfilado, f ≈ 0.9992, con lo que
Amdahl predice S(12) = 1/(0.0008 + 0.9992/12) ≈ 11.9. El speedup real es 7.1.
La f "experimental" (≈ 0.935) es mucho menor que la f medida; la diferencia
(≈ 6 % del tiempo) es **sobrecarga del paralelismo**, no código serial. La métrica de
Karp-Flatt lo confirma: e ≈ 0.05–0.07 aparece ya con p = 2 y se mantiene casi
constante, en vez de ser ≈ 0.0008. Amdahl con f ajustada sirve como modelo
descriptivo, pero esa f incluye efectos de hardware que la ley no modela.

**2. Frecuencia del procesador (turbo).** El Ryzen 5 4600H sube hasta ~4.0 GHz con
un solo núcleo activo, pero con todos los núcleos ocupados baja su frecuencia para
no exceder el límite térmico y de potencia de la laptop. Así, cada hilo trabaja más
lento cuando hay más hilos: la línea base T₁ se benefició del turbo máximo. Este
efecto explica la pérdida que aparece desde p = 2 (eficiencia 0.95) y crece hasta
p = 6 (0.75–0.79).

**3. Hilos lógicos (SMT) después de 6.** Sólo hay 6 núcleos físicos. De p = 6 a
p = 12 el speedup pasa de 4.49 a 7.08 (×1.58, no ×2): dos hilos lógicos comparten las
mismas unidades de punto flotante y la misma caché L1/L2 de un núcleo. SMT ayuda
porque llena "huecos" mientras un hilo espera memoria, pero no duplica el cómputo;
por eso la eficiencia cae a ~0.58 en p = 12.

**4. Ancho de banda de memoria.** Cada iteración lee X completo (251 MB). Con p = 12:
30 × 251 MB / 0.61 s ≈ **12.4 GB/s**, una fracción importante del ancho de banda
práctico de la RAM DDR4 de doble canal de una laptop (~25–35 GB/s). A más hilos el
kernel se vuelve cada vez más limitado por memoria que por cómputo (intensidad
aritmética baja: 7 centroides × 3 flops por cada float leído).

**5. Sincronización y balance de carga: no son el problema.** El reparto estático en
bloques iguales está balanceado (el costo por punto es constante: siempre k·d
operaciones). La barrera y la reducción por iteración son de 12 × 7 × 54 floats
(≈ 36 KB): microsegundos frente a ~20 ms por iteración. Con p = 1, la versión
compartida tarda 4.345 s vs 4.311 s secuencial: la estructura paralela sólo agrega 0.8 %.

**6. Memoria compartida vs. distribuida.** En el tiempo de cómputo son
prácticamente iguales (la distribuida es ligeramente mejor en p = 4–8: cada proceso
tiene su propio bloque contiguo en memoria, no comparte estructuras con otros y sólo
intercambia ≈ 3 KB por iteración). La gran diferencia está en la **preparación**:
arrancar p intérpretes de Python (en Windows con `spawn`), importar Numba y copiar
251 MB por tuberías cuesta **2.3–4.2 s**, más que el propio cómputo. De extremo a extremo
la versión distribuida apenas iguala a la secuencial (speedup 0.9–1.1) con 30
iteraciones. Punto de equilibrio para p = 6: el ahorro es (4.311 − 0.907)/30 =
0.113 s por iteración, así que se necesitan ≈ 3.47 / 0.113 ≈ **31 iteraciones** sólo
para recuperar la preparación. En un clúster real con MPI cada nodo leería su parte
del archivo localmente (sin pasar todo por el maestro) y los procesos se lanzarían
una vez, así que este costo se amortiza.

**7. Variabilidad.** Las desviaciones estándar son pequeñas (< 3 %), salvo
distribuida p = 1 (una corrida atípica de 4.9 s) y p = 12 (0.071 s): con 12 hilos se
compite con los procesos del sistema operativo por los mismos núcleos.

## 8. Conclusiones

- Ambas versiones paralelas son correctas (mismos resultados que la secuencial y que scikit-learn).
- El cómputo de K-Means escala bien hasta los núcleos físicos (4.5–4.8× con 6) y llega a ~7× con 12 hilos lógicos.
- El límite real no es la parte secuencial del algoritmo (0.08 %) sino el hardware: reducción de frecuencia turbo, SMT y ancho de banda de memoria.
- Memoria compartida es la mejor opción en una sola máquina: no copia datos ni arranca procesos. Memoria distribuida sólo conviene cuando el número de iteraciones (o el tamaño de datos por nodo) amortiza la preparación, o cuando los datos no caben en una sola máquina.
- Mejoras posibles: usar float32 (mitad de tráfico de memoria), calcular distancias con la forma ‖x‖² − 2x·c + ‖c‖² vía BLAS, o una versión GPU (CuPy/numba.cuda).

## 9. Declaración de uso de inteligencia artificial

Se utilizó el asistente de IA **Claude (Anthropic), mediante Claude Code**, para:
generar la estructura del repositorio, escribir el código de las tres versiones y
de los scripts de experimentos/gráficas, redactar el README y un primer borrador de
este reporte e interpretación. Los experimentos se ejecutaron en el equipo descrito y
todos los números provienen de esas mediciones (`resultados/mediciones.csv`).
El alumno definió el proyecto a partir de las instrucciones de la actividad, revisó
los resultados y estudió el código para poder explicar cada parte en la presentación.

## Referencias

- Blackard, J. (1998). *Covertype* [Dataset]. UCI Machine Learning Repository.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Trans. Information Theory*, 28(2), 129–137.
- Pacheco, P. y Malensek, M. (2021). *An Introduction to Parallel Programming* (2.ª ed.). Morgan Kaufmann.
- Grama, A., Gupta, A., Karypis, G. y Kumar, V. (2003). *Introduction to Parallel Computing* (2.ª ed.). Addison-Wesley.
- Karp, A. y Flatt, H. (1990). Measuring parallel processor performance. *Communications of the ACM*, 33(5), 539–543.
- Documentación de Numba (parallel / prange) y de Python `multiprocessing`.
