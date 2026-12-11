# Verificación de correctitud

Datos: Covertype 581012 x 54, k = 7, 30 iteraciones, mismos centroides iniciales (semilla 42). Referencia: versión secuencial.

| Versión | Máx. dif. centroides | Dif. relativa inercia | Etiquetas iguales | Resultado |
|---|---|---|---|---|
| Memoria compartida (Numba), p=2 | 1.94e-12 | 2.67e-14 | 100.0000 % | OK |
| Memoria distribuida (procesos), p=2 | 1.94e-12 | 2.67e-14 | 100.0000 % | OK |
| Memoria compartida (Numba), p=4 | 4.73e-12 | 3.29e-14 | 100.0000 % | OK |
| Memoria distribuida (procesos), p=4 | 4.73e-12 | 3.29e-14 | 100.0000 % | OK |
| Memoria compartida (Numba), p=8 | 3.68e-12 | 3.22e-14 | 100.0000 % | OK |
| Memoria distribuida (procesos), p=8 | 3.68e-12 | 3.19e-14 | 100.0000 % | OK |
| scikit-learn KMeans (lloyd), 30 iter. | 3.05e-12 | 1.59e-15 | 99.9993 % | OK (tol. 1e-6) |

**Resultado global: TODAS LAS VERSIONES COINCIDEN**
