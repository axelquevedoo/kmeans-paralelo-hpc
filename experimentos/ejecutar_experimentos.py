"""
Experimentos de rendimiento.

Para cada versión y cada número de hilos/procesos p ejecuta REPETICIONES corridas
de K-Means (30 iteraciones fijas, mismo trabajo en todas) y guarda los tiempos en
resultados/mediciones.csv. Se usa time.perf_counter.

Uso:  python -m experimentos.ejecutar_experimentos [--repeticiones 5] [--p 1 2 4 6 8 12]
"""
import argparse
import csv
import os

from comun.datos import cargar_datos
from comun.kmeans_base import inicializar_centroides
from secuencial.kmeans_secuencial import kmeans_secuencial, calentar as calentar_sec
from paralelo_memoria_compartida.kmeans_numba import kmeans_numba, calentar as calentar_numba
from paralelo_memoria_distribuida.kmeans_procesos import kmeans_procesos

K, MAX_ITER = 7, 30
DIR_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados")
CAMPOS = ["version", "p", "repeticion", "t_computo", "t_preparacion", "t_asignacion",
          "inercia", "n_iter"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeticiones", type=int, default=5)
    ap.add_argument("--p", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
    args = ap.parse_args()

    X = cargar_datos()
    C0 = inicializar_centroides(X, K)
    calentar_sec()
    calentar_numba()
    os.makedirs(DIR_RES, exist_ok=True)
    ruta = os.path.join(DIR_RES, "mediciones.csv")

    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()

        def guardar(version, p, rep, r):
            w.writerow({"version": version, "p": p, "repeticion": rep,
                        "t_computo": f"{r['t_computo']:.6f}",
                        "t_preparacion": f"{r['t_preparacion']:.6f}",
                        "t_asignacion": f"{r.get('t_asignacion', 0.0):.6f}",
                        "inercia": f"{r['inercia']:.6f}", "n_iter": r["n_iter"]})
            f.flush()
            print(f"{version:<12} p={p:<3} rep={rep}  cómputo={r['t_computo']:.3f} s  "
                  f"preparación={r['t_preparacion']:.3f} s")

        for rep in range(1, args.repeticiones + 1):
            guardar("secuencial", 1, rep, kmeans_secuencial(X, C0, MAX_ITER))
        for p in args.p:
            for rep in range(1, args.repeticiones + 1):
                guardar("compartida", p, rep, kmeans_numba(X, C0, p, MAX_ITER))
        for p in args.p:
            for rep in range(1, args.repeticiones + 1):
                guardar("distribuida", p, rep, kmeans_procesos(X, C0, p, MAX_ITER))
    print(f"\nMediciones guardadas en {ruta}")


if __name__ == "__main__":
    main()
