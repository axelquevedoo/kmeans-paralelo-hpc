"""
Núcleo común de K-Means (algoritmo de Lloyd) compartido por todas las versiones.

Cada iteración de K-Means tiene dos pasos:
  1) Asignación: cada punto se asigna al centroide más cercano (distancia euclidiana²).
     -> Es el paso costoso: O(n * k * d) y cada punto es independiente (paralelizable).
  2) Actualización: cada centroide = promedio de los puntos asignados.
     -> Se calcula a partir de sumas parciales y conteos por clúster (reducción).

La función `asignar_y_acumular` hace el paso 1 y además acumula las sumas y conteos
que necesita el paso 2. Así, cualquier versión paralela sólo tiene que repartir los
puntos, ejecutar este kernel sobre su bloque y REDUCIR (sumar) los resultados parciales.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def asignar_y_acumular(X, C):
    """Asigna cada fila de X a su centroide más cercano y acumula sumas/conteos.

    Parámetros
    ----------
    X : ndarray (n, d) float64   Bloque de datos.
    C : ndarray (k, d) float64   Centroides actuales.

    Regresa
    -------
    etiquetas : ndarray (n,) int64    Índice del centroide asignado a cada punto.
    sumas     : ndarray (k, d) float64 Suma de los puntos asignados a cada clúster.
    conteos   : ndarray (k,) int64    Número de puntos por clúster.
    inercia   : float                 Suma de distancias² al centroide asignado (SSE).
    """
    n, d = X.shape
    k = C.shape[0]
    etiquetas = np.empty(n, dtype=np.int64)
    sumas = np.zeros((k, d), dtype=np.float64)
    conteos = np.zeros(k, dtype=np.int64)
    inercia = 0.0
    for i in range(n):
        mejor = 0
        mejor_dist = np.inf
        for j in range(k):
            dist = 0.0
            for t in range(d):
                diff = X[i, t] - C[j, t]
                dist += diff * diff
            if dist < mejor_dist:  # en empate gana el índice menor (determinista)
                mejor_dist = dist
                mejor = j
        etiquetas[i] = mejor
        inercia += mejor_dist
        conteos[mejor] += 1
        for t in range(d):
            sumas[mejor, t] += X[i, t]
    return etiquetas, sumas, conteos, inercia


def actualizar_centroides(sumas, conteos, C_anterior):
    """Paso 2 (secuencial en todas las versiones): nuevos centroides = sumas / conteos.

    Si un clúster queda vacío conserva su centroide anterior.
    """
    C_nuevo = C_anterior.copy()
    no_vacios = conteos > 0
    C_nuevo[no_vacios] = sumas[no_vacios] / conteos[no_vacios, None]
    return C_nuevo


def inicializar_centroides(X, k, semilla=42):
    """Elige k puntos distintos al azar (con semilla fija) como centroides iniciales.

    Todas las versiones usan exactamente los mismos centroides iniciales para que
    sus resultados sean comparables.
    """
    rng = np.random.default_rng(semilla)
    idx = rng.choice(X.shape[0], size=k, replace=False)
    return X[idx].copy()


def desplazamiento(C_anterior, C_nuevo):
    """Máximo desplazamiento (norma euclidiana) de un centroide entre iteraciones."""
    return float(np.sqrt(((C_nuevo - C_anterior) ** 2).sum(axis=1)).max())
