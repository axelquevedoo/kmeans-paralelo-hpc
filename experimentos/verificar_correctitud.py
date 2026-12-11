"""
Verificación de correctitud.

Compara la versión secuencial contra las dos versiones paralelas (con varios valores
de p) y además contra la implementación de referencia de scikit-learn (KMeans,
algoritmo de Lloyd con los mismos centroides iniciales).

Criterios:
  * Centroides: diferencia absoluta máxima <= 1e-8.
  * Inercia (SSE): diferencia relativa <= 1e-9.
  * Etiquetas: % de puntos con la misma asignación (se espera 100 %).
Las pequeñas diferencias (~1e-12) se deben a que en paralelo las sumas en punto
flotante se hacen en distinto orden (la suma flotante no es asociativa).

Uso:  python -m experimentos.verificar_correctitud
"""
import os
import sys

import numpy as np

from comun.datos import cargar_datos
from comun.kmeans_base import inicializar_centroides
from secuencial.kmeans_secuencial import kmeans_secuencial, calentar as calentar_sec
from paralelo_memoria_compartida.kmeans_numba import kmeans_numba, calentar as calentar_numba
from paralelo_memoria_distribuida.kmeans_procesos import kmeans_procesos

K, MAX_ITER = 7, 30
TOL_CENTROIDES, TOL_INERCIA = 1e-8, 1e-9
DIR_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados")


def comparar(nombre, ref, r):
    dc = float(np.abs(ref["centroides"] - r["centroides"]).max())
    di = abs(ref["inercia"] - r["inercia"]) / ref["inercia"]
    coinc = 100.0 * float((ref["etiquetas"] == r["etiquetas"]).mean())
    ok = dc <= TOL_CENTROIDES and di <= TOL_INERCIA and coinc == 100.0
    return (f"| {nombre} | {dc:.2e} | {di:.2e} | {coinc:.4f} % | "
            f"{'OK' if ok else 'FALLA'} |"), ok


def main():
    X = cargar_datos()
    C0 = inicializar_centroides(X, K)
    calentar_sec()
    calentar_numba()
    ref = kmeans_secuencial(X, C0, max_iter=MAX_ITER)

    filas, todo_ok = [], True
    for p in (2, 4, 8):
        fila, ok = comparar(f"Memoria compartida (Numba), p={p}", ref, kmeans_numba(X, C0, p, MAX_ITER))
        filas.append(fila); todo_ok &= ok
        fila, ok = comparar(f"Memoria distribuida (procesos), p={p}", ref, kmeans_procesos(X, C0, p, MAX_ITER))
        filas.append(fila); todo_ok &= ok

    # Referencia externa: scikit-learn con los mismos centroides iniciales.
    # sklearn para cuando las etiquetas ya no cambian, así que comparamos contra
    # nuestra versión secuencial ejecutada el mismo número de iteraciones.
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=K, init=C0, n_init=1, max_iter=MAX_ITER, tol=0.0,
                algorithm="lloyd").fit(X)
    ref_sk = kmeans_secuencial(X, C0, max_iter=km.n_iter_)
    # Nuestra inercia es la de la última asignación (antes de mover centroides);
    # la de sklearn se calcula con los centroides finales, así que la recalculamos.
    sk = {"centroides": km.cluster_centers_, "etiquetas": km.labels_,
          "inercia": float(((X - km.cluster_centers_[km.labels_]) ** 2).sum())}
    ref_sk["inercia"] = float(((X - ref_sk["centroides"][km.labels_]) ** 2).sum())
    fila, ok = comparar(f"scikit-learn KMeans (lloyd), {km.n_iter_} iter.", ref_sk, sk)
    # sklearn usa otro método para las distancias (||x||²-2x·c+||c||²), por eso se
    # acepta una tolerancia más amplia en centroides.
    dc = float(np.abs(ref_sk["centroides"] - sk["centroides"]).max())
    ok_sk = dc <= 1e-6 and float((ref_sk["etiquetas"] == sk["etiquetas"]).mean()) >= 0.9999
    fila = fila.rsplit("|", 2)[0] + f"| {'OK' if ok_sk else 'FALLA'} (tol. 1e-6) |"
    filas.append(fila); todo_ok &= ok_sk

    salida = [
        "# Verificación de correctitud",
        "",
        f"Datos: Covertype {X.shape[0]} x {X.shape[1]}, k = {K}, {MAX_ITER} iteraciones, "
        "mismos centroides iniciales (semilla 42). Referencia: versión secuencial.",
        "",
        "| Versión | Máx. dif. centroides | Dif. relativa inercia | Etiquetas iguales | Resultado |",
        "|---|---|---|---|---|",
        *filas,
        "",
        f"**Resultado global: {'TODAS LAS VERSIONES COINCIDEN' if todo_ok else 'HAY DIFERENCIAS'}**",
    ]
    texto = "\n".join(salida)
    print(texto)
    os.makedirs(DIR_RES, exist_ok=True)
    with open(os.path.join(DIR_RES, "verificacion_correctitud.md"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    return 0 if todo_ok else 1


if __name__ == "__main__":
    sys.exit(main())
