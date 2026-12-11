"""
Carga del dataset.

Fuente principal: Covertype (UCI / scikit-learn), 581 012 parcelas forestales de
Colorado descritas con 54 variables cartográficas (altitud, pendiente, distancia a
agua, tipo de suelo, etc.). Hay 7 tipos de cobertura forestal, por eso se usa k = 7.
Problema real: segmentar el terreno en grupos homogéneos sin usar etiquetas.

Las variables se estandarizan (media 0, desviación 1) para que ninguna domine la
distancia euclidiana. El resultado se guarda en datos/covtype_std.npy para no
repetir el preprocesamiento.

Fuente alternativa: datos sintéticos (make_blobs) por si no hay internet.
"""
import os
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_DATOS = os.path.join(RAIZ, "datos")


def cargar_covtype():
    ruta_cache = os.path.join(DIR_DATOS, "covtype_std.npy")
    if os.path.exists(ruta_cache):
        return np.load(ruta_cache)
    from sklearn.datasets import fetch_covtype
    os.makedirs(DIR_DATOS, exist_ok=True)
    X = fetch_covtype(data_home=DIR_DATOS).data.astype(np.float64)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - X.mean(axis=0)) / std
    X = np.ascontiguousarray(X)
    np.save(ruta_cache, X)
    return X


def cargar_sintetico(n=500_000, d=54, k=7, semilla=0):
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=n, n_features=d, centers=k, random_state=semilla)
    return np.ascontiguousarray(X, dtype=np.float64)


def cargar_datos(fuente="covtype"):
    if fuente == "covtype":
        return cargar_covtype()
    if fuente == "sintetico":
        return cargar_sintetico()
    raise ValueError(f"Fuente desconocida: {fuente}")
