"""
Versión PARALELA 2 — MEMORIA DISTRIBUIDA con procesos y paso de mensajes.

Se simula el modelo de MPI (cada proceso tiene SU PROPIA memoria y sólo se comunican
enviando mensajes) usando `multiprocessing.Process` + `Pipe`. Esto funciona igual en
Windows, Linux y macOS sin instalar MPI. El patrón de comunicación es el mismo que
se usaría con mpi4py:

    MPI                         | Aquí
    ----------------------------|----------------------------------------------
    Scatter(X)                  | el maestro envía a cada trabajador su bloque de X
    Bcast(C)                    | el maestro envía los centroides a todos
    Reduce(sumas, conteos, SSE) | cada trabajador regresa sus parciales y el
                                |   maestro los suma
    Gather(etiquetas)           | al final, el maestro recolecta las etiquetas

Costos que NO existen en la versión de memoria compartida y que explican parte de
la pérdida de eficiencia:
  * Arranque de procesos (en Windows `spawn` = un intérprete de Python nuevo).
  * Copia/serialización de los datos al repartirlos (Scatter).
  * Un viaje de ida y vuelta de mensajes por iteración (Bcast + Reduce).

Ejecución directa:  python -m paralelo_memoria_distribuida.kmeans_procesos 4
"""
import sys
import time
import multiprocessing as mp
import numpy as np

from comun.kmeans_base import actualizar_centroides, desplazamiento


def _trabajador(conn):
    """Código que ejecuta cada proceso trabajador (equivalente a un rank != 0 en MPI)."""
    from comun.kmeans_base import asignar_y_acumular
    X_local = conn.recv()                       # recibe su bloque (Scatter)
    asignar_y_acumular(X_local[:2], X_local[:2].copy())  # carga el JIT antes de medir
    conn.send("listo")
    etiquetas = None
    while True:
        msg = conn.recv()
        if msg is None:                         # señal de fin
            break
        if isinstance(msg, str) and msg == "etiquetas":
            conn.send(etiquetas)                # Gather final
            continue
        C = msg                                 # centroides (Bcast)
        etiquetas, sumas, conteos, inercia = asignar_y_acumular(X_local, C)
        conn.send((sumas, conteos, inercia))    # parciales para la reducción
    conn.close()


class GrupoProcesos:
    """Arranca p procesos y les reparte los datos (bloques contiguos balanceados)."""

    def __init__(self, X, p):
        ctx = mp.get_context("spawn")           # mismo comportamiento en todos los SO
        self.conexiones, self.procesos = [], []
        for _ in range(p):
            padre, hijo = ctx.Pipe()
            proc = ctx.Process(target=_trabajador, args=(hijo,), daemon=True)
            proc.start()
            self.conexiones.append(padre)
            self.procesos.append(proc)
        for conn, bloque in zip(self.conexiones, np.array_split(X, p)):
            conn.send(np.ascontiguousarray(bloque))
        for conn in self.conexiones:
            assert conn.recv() == "listo"

    def paso(self, C):
        for conn in self.conexiones:            # Bcast de centroides
            conn.send(C)
        sumas, conteos, inercia = None, None, 0.0
        for conn in self.conexiones:            # Reduce
            s, c, e = conn.recv()
            sumas = s if sumas is None else sumas + s
            conteos = c if conteos is None else conteos + c
            inercia += e
        return sumas, conteos, inercia

    def etiquetas(self):
        for conn in self.conexiones:
            conn.send("etiquetas")
        return np.concatenate([conn.recv() for conn in self.conexiones])

    def cerrar(self):
        for conn in self.conexiones:
            conn.send(None)
        for proc in self.procesos:
            proc.join()


def kmeans_procesos(X, C0, p, max_iter=30, tol=0.0):
    """K-Means con p procesos en memoria distribuida.

    t_preparacion = arranque de procesos + reparto de datos (se reporta aparte).
    t_computo     = sólo las iteraciones (comparable con las otras versiones).
    """
    t0 = time.perf_counter()
    grupo = GrupoProcesos(X, p)
    t_preparacion = time.perf_counter() - t0
    try:
        C = C0.copy()
        t1 = time.perf_counter()
        for it in range(1, max_iter + 1):
            sumas, conteos, inercia = grupo.paso(C)
            C_nuevo = actualizar_centroides(sumas, conteos, C)
            mov = desplazamiento(C, C_nuevo)
            C = C_nuevo
            if mov <= tol:
                break
        t_computo = time.perf_counter() - t1
        etiquetas = grupo.etiquetas()
    finally:
        grupo.cerrar()
    return {"centroides": C, "etiquetas": etiquetas, "inercia": inercia,
            "n_iter": it, "t_computo": t_computo, "t_preparacion": t_preparacion}


if __name__ == "__main__":
    from comun.datos import cargar_datos
    from comun.kmeans_base import inicializar_centroides
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    X = cargar_datos()
    C0 = inicializar_centroides(X, 7)
    r = kmeans_procesos(X, C0, p)
    print(f"[Procesos, {p}] iteraciones: {r['n_iter']}  inercia: {r['inercia']:.4f}  "
          f"tiempo cómputo: {r['t_computo']:.3f} s  preparación: {r['t_preparacion']:.3f} s")
