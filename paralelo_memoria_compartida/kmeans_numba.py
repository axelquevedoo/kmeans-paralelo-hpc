"""
Versión PARALELA 1 — MEMORIA COMPARTIDA con hilos (Numba `prange`, backend tipo OpenMP).

Idea:
  * Todos los hilos ven el MISMO arreglo X en memoria (no se copian datos).
  * Los n puntos se dividen en `p` bloques contiguos; cada hilo procesa un bloque
    (descomposición de datos, reparto estático y balanceado).
  * Para evitar condiciones de carrera, cada hilo escribe sus sumas/conteos en su
    propia "rebanada" de un arreglo de acumuladores privados (partial[b]).
    No hay locks ni operaciones atómicas.
  * Al terminar el `prange` (barrera implícita), el hilo principal REDUCE los
    acumuladores parciales (suma de p matrices k x d) y actualiza centroides.

Ejecución directa:  python -m paralelo_memoria_compartida.kmeans_numba 4
"""
import sys
import time
import numpy as np
import numba
from numba import njit, prange

from comun.kmeans_base import actualizar_centroides, desplazamiento


@njit(parallel=True, cache=True)
def asignar_y_acumular_paralelo(X, C, n_bloques):
    n, d = X.shape
    k = C.shape[0]
    etiquetas = np.empty(n, dtype=np.int64)
    # Acumuladores privados por bloque/hilo -> sin condiciones de carrera
    sumas_parc = np.zeros((n_bloques, k, d), dtype=np.float64)
    conteos_parc = np.zeros((n_bloques, k), dtype=np.int64)
    inercia_parc = np.zeros(n_bloques, dtype=np.float64)
    tam = (n + n_bloques - 1) // n_bloques

    for b in prange(n_bloques):           # cada iteración de b la ejecuta un hilo
        ini = b * tam
        fin = min(n, ini + tam)
        for i in range(ini, fin):
            mejor = 0
            mejor_dist = np.inf
            for j in range(k):
                dist = 0.0
                for t in range(d):
                    diff = X[i, t] - C[j, t]
                    dist += diff * diff
                if dist < mejor_dist:
                    mejor_dist = dist
                    mejor = j
            etiquetas[i] = mejor
            inercia_parc[b] += mejor_dist
            conteos_parc[b, mejor] += 1
            for t in range(d):
                sumas_parc[b, mejor, t] += X[i, t]

    # Reducción (secuencial, costo O(p*k*d), despreciable frente a O(n*k*d))
    sumas = np.zeros((k, d), dtype=np.float64)
    conteos = np.zeros(k, dtype=np.int64)
    inercia = 0.0
    for b in range(n_bloques):
        sumas += sumas_parc[b]
        conteos += conteos_parc[b]
        inercia += inercia_parc[b]
    return etiquetas, sumas, conteos, inercia


def kmeans_numba(X, C0, p, max_iter=30, tol=0.0):
    """K-Means con p hilos en memoria compartida."""
    numba.set_num_threads(p)
    C = C0.copy()
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        etiquetas, sumas, conteos, inercia = asignar_y_acumular_paralelo(X, C, p)
        C_nuevo = actualizar_centroides(sumas, conteos, C)
        mov = desplazamiento(C, C_nuevo)
        C = C_nuevo
        if mov <= tol:
            break
    t_computo = time.perf_counter() - t0
    return {"centroides": C, "etiquetas": etiquetas, "inercia": inercia,
            "n_iter": it, "t_computo": t_computo, "t_preparacion": 0.0}


def calentar():
    """Compila el kernel paralelo antes de medir."""
    X = np.random.rand(10, 3)
    asignar_y_acumular_paralelo(X, X[:2].copy(), 2)


if __name__ == "__main__":
    from comun.datos import cargar_datos
    from comun.kmeans_base import inicializar_centroides
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    X = cargar_datos()
    C0 = inicializar_centroides(X, 7)
    calentar()
    r = kmeans_numba(X, C0, p)
    print(f"[Numba, {p} hilos] iteraciones: {r['n_iter']}  inercia: {r['inercia']:.4f}  "
          f"tiempo: {r['t_computo']:.3f} s")
