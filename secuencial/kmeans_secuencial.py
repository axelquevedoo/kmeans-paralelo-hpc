"""
Versión SECUENCIAL de K-Means: es la referencia (línea base) de todas las mediciones.

Usa el mismo kernel compilado con Numba (`asignar_y_acumular`) que las versiones
paralelas, pero ejecutado en un solo hilo sobre todos los datos. Así la comparación
es justa: la única diferencia con las versiones paralelas es el reparto del trabajo.

Ejecución directa:  python -m secuencial.kmeans_secuencial
"""
import time
import numpy as np

from comun.kmeans_base import (asignar_y_acumular, actualizar_centroides,
                               desplazamiento)


def kmeans_secuencial(X, C0, max_iter=30, tol=0.0):
    """K-Means de Lloyd secuencial.

    Además del tiempo total mide por separado el tiempo del paso de asignación
    (la parte paralelizable) para estimar la fracción paralela `f` de Amdahl.
    """
    C = C0.copy()
    t_asignacion = 0.0
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        ta = time.perf_counter()
        etiquetas, sumas, conteos, inercia = asignar_y_acumular(X, C)
        t_asignacion += time.perf_counter() - ta
        C_nuevo = actualizar_centroides(sumas, conteos, C)
        mov = desplazamiento(C, C_nuevo)
        C = C_nuevo
        if mov <= tol:
            break
    t_computo = time.perf_counter() - t0
    return {
        "centroides": C, "etiquetas": etiquetas, "inercia": inercia,
        "n_iter": it, "t_computo": t_computo, "t_preparacion": 0.0,
        "t_asignacion": t_asignacion,
    }


def calentar():
    """Compila (o carga de caché) el kernel para no medir el tiempo de compilación JIT."""
    X = np.random.rand(10, 3)
    asignar_y_acumular(X, X[:2].copy())


if __name__ == "__main__":
    from comun.datos import cargar_datos
    from comun.kmeans_base import inicializar_centroides
    X = cargar_datos()
    C0 = inicializar_centroides(X, 7)
    calentar()
    r = kmeans_secuencial(X, C0)
    print(f"Datos: {X.shape}  iteraciones: {r['n_iter']}  inercia: {r['inercia']:.4f}")
    print(f"Tiempo: {r['t_computo']:.3f} s  (asignación: {r['t_asignacion']:.3f} s, "
          f"{100 * r['t_asignacion'] / r['t_computo']:.2f} % del total)")
