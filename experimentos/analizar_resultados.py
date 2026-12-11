"""
Análisis de rendimiento: calcula media, desviación estándar, speedup, eficiencia,
fracción paralela de Amdahl y métrica de Karp-Flatt; genera tablas y gráficas.

Fórmulas:
  Speedup        S(p) = T_secuencial / T(p)
  Eficiencia     E(p) = S(p) / p
  Amdahl         S(p) = 1 / ((1 - f) + f / p)
    -> despejando f para cada p:  f = (1 - 1/S) / (1 - 1/p)
    -> ajuste global: 1/S = (1 - f) + f * (1/p) es lineal en 1/p; se ajusta f por
       mínimos cuadrados con todos los p > 1.
  Karp-Flatt     e(p) = (1/S - 1/p) / (1 - 1/p)   (fracción serial experimental;
                 si crece con p, la pérdida viene de sobrecarga, no de código serial)

Uso:  python -m experimentos.analizar_resultados
"""
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_RES = os.path.join(RAIZ, "resultados")

# Colores por modelo (fijos) + marcador distinto para no depender sólo del color
ESTILO = {
    "compartida": dict(color="#257de0", marker="o", label="Memoria compartida (Numba, hilos)"),
    "distribuida": dict(color="#f47230", marker="s", label="Memoria distribuida (procesos)"),
}
GRIS = "#6b6b6b"
TEXTO = "#1f1f1f"


def cargar():
    datos = defaultdict(lambda: defaultdict(list))
    prep = defaultdict(lambda: defaultdict(list))
    asig = []
    with open(os.path.join(DIR_RES, "mediciones.csv"), encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            v, p = fila["version"], int(fila["p"])
            datos[v][p].append(float(fila["t_computo"]))
            prep[v][p].append(float(fila["t_preparacion"]))
            if v == "secuencial":
                asig.append(float(fila["t_asignacion"]) / float(fila["t_computo"]))
    return datos, prep, asig


def f_amdahl_ajuste(ps, S):
    """Ajuste de mínimos cuadrados de 1/S = (1-f) + f/p  ->  1/S - 1 = f (1/p - 1)."""
    x = 1.0 / np.asarray(ps) - 1.0
    y = 1.0 / np.asarray(S) - 1.0
    return float((x @ y) / (x @ x))


def amdahl(p, f):
    return 1.0 / ((1.0 - f) + f / p)


def estilo_ejes(ax, titulo, xlabel, ylabel):
    ax.set_title(titulo, fontsize=12, color=TEXTO, loc="left")
    ax.set_xlabel(xlabel, color=TEXTO)
    ax.set_ylabel(ylabel, color=TEXTO)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bdbdbd")
    ax.tick_params(colors=TEXTO)


def main():
    datos, prep, frac_asig = cargar()
    t_seq = np.array(datos["secuencial"][1])
    T1, sd1 = t_seq.mean(), t_seq.std(ddof=1)
    f_medida = float(np.mean(frac_asig))

    resumen = {}
    filas_md = []
    for v in ("compartida", "distribuida"):
        ps = sorted(datos[v])
        medias = np.array([np.mean(datos[v][p]) for p in ps])
        sds = np.array([np.std(datos[v][p], ddof=1) for p in ps])
        preps = np.array([np.mean(prep[v][p]) for p in ps])
        S = T1 / medias
        E = S / np.array(ps)
        mask = np.array(ps) > 1
        f_por_p = np.full(len(ps), np.nan)
        kf = np.full(len(ps), np.nan)
        pp = np.array(ps, dtype=float)
        f_por_p[mask] = (1 - 1 / S[mask]) / (1 - 1 / pp[mask])
        kf[mask] = (1 / S[mask] - 1 / pp[mask]) / (1 - 1 / pp[mask])
        f_fit = f_amdahl_ajuste(pp[mask], S[mask])
        # Speedup "extremo a extremo" incluyendo arranque y reparto de datos
        S_total = T1 / (medias + preps)
        resumen[v] = dict(ps=ps, medias=medias, sds=sds, preps=preps, S=S, E=E,
                          f_por_p=f_por_p, kf=kf, f_fit=f_fit, S_total=S_total)
        for i, p in enumerate(ps):
            filas_md.append(
                f"| {ESTILO[v]['label']} | {p} | {medias[i]:.3f} ± {sds[i]:.3f} | "
                f"{preps[i]:.3f} | {S[i]:.2f} | {E[i]:.2f} | "
                f"{'—' if np.isnan(f_por_p[i]) else f'{f_por_p[i]:.3f}'} | "
                f"{'—' if np.isnan(kf[i]) else f'{kf[i]:.3f}'} | {S_total[i]:.2f} |")

    # ---------- Tablas ----------
    with open(os.path.join(DIR_RES, "resumen.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "p", "t_media_s", "t_desv_s", "t_preparacion_s", "speedup",
                    "eficiencia", "f_amdahl", "karp_flatt", "speedup_con_preparacion"])
        w.writerow(["secuencial", 1, f"{T1:.6f}", f"{sd1:.6f}", 0, 1, 1, "", "", 1])
        for v, r in resumen.items():
            for i, p in enumerate(r["ps"]):
                w.writerow([v, p, f"{r['medias'][i]:.6f}", f"{r['sds'][i]:.6f}",
                            f"{r['preps'][i]:.6f}", f"{r['S'][i]:.4f}", f"{r['E'][i]:.4f}",
                            "" if np.isnan(r['f_por_p'][i]) else f"{r['f_por_p'][i]:.4f}",
                            "" if np.isnan(r['kf'][i]) else f"{r['kf'][i]:.4f}",
                            f"{r['S_total'][i]:.4f}"])

    n_rep = len(t_seq)
    md = [
        "# Resultados de rendimiento",
        "",
        f"Repeticiones por configuración: {n_rep}. Tiempos en segundos (media ± desviación "
        "estándar muestral) de 30 iteraciones de K-Means sobre Covertype (581 012 × 54, k = 7).",
        "",
        f"**Línea base secuencial:** T₁ = {T1:.3f} ± {sd1:.3f} s",
        "",
        f"**Fracción paralelizable medida con perfilado** (tiempo del paso de asignación / "
        f"tiempo total en la versión secuencial): f ≈ {f_medida:.4f}",
        "",
        "| Versión | p | Tiempo cómputo (s) | Preparación (s) | Speedup | Eficiencia | f Amdahl (despejada) | Karp-Flatt | Speedup incl. preparación |",
        "|---|---|---|---|---|---|---|---|---|",
        *filas_md,
        "",
        "**Fracción paralela f ajustada (mínimos cuadrados, Ley de Amdahl):**",
        "",
        *[f"- {ESTILO[v]['label']}: f = {r['f_fit']:.4f}  →  speedup máximo teórico "
          f"1/(1−f) = {1 / (1 - r['f_fit']):.1f}" for v, r in resumen.items()],
        "",
    ]
    with open(os.path.join(DIR_RES, "tabla_resultados.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))

    p_max = max(max(r["ps"]) for r in resumen.values())

    # ---------- Gráfica 1: tiempo vs núcleos ----------
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for v, r in resumen.items():
        ax.errorbar(r["ps"], r["medias"], yerr=r["sds"], linewidth=2, markersize=7,
                    capsize=4, **ESTILO[v])
    ax.axhline(T1, color=GRIS, linestyle="--", linewidth=1.5, label=f"Secuencial ({T1:.2f} s)")
    ax.set_xticks(sorted(set(sum((r["ps"] for r in resumen.values()), []))))
    ax.set_ylim(bottom=0)
    estilo_ejes(ax, "Tiempo de 30 iteraciones de K-Means vs. número de núcleos",
                "Hilos / procesos (p)", "Tiempo (s), media ± desv. est.")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_RES, "tiempo_vs_nucleos.png"))
    plt.close(fig)

    # ---------- Gráfica 2: speedup real vs ideal (y Amdahl) ----------
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    xs = np.linspace(1, p_max, 200)
    ax.plot([1, p_max], [1, p_max], color=GRIS, linestyle="--", linewidth=1.5,
            label="Ideal (S = p)")
    for v, r in resumen.items():
        ax.plot(r["ps"], r["S"], linewidth=2, markersize=7, **ESTILO[v])
        ax.plot(xs, amdahl(xs, r["f_fit"]), color=ESTILO[v]["color"], linestyle=":",
                linewidth=1.5, label=f"Amdahl ajustado, f = {r['f_fit']:.3f}")
    ax.axvline(6, color="#bdbdbd", linewidth=1)
    ax.text(6.1, 0.4, "6 núcleos físicos", color=GRIS, fontsize=8)
    estilo_ejes(ax, "Speedup real vs. ideal", "Hilos / procesos (p)", "Speedup S(p) = T₁ / T(p)")
    ax.set_xticks(resumen["compartida"]["ps"])
    ax.set_ylim(0, p_max + 0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_RES, "speedup_real_vs_ideal.png"))
    plt.close(fig)

    # ---------- Gráfica 3: eficiencia ----------
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for v, r in resumen.items():
        ax.plot(r["ps"], r["E"], linewidth=2, markersize=7, **ESTILO[v])
    ax.axhline(1, color=GRIS, linestyle="--", linewidth=1.5, label="Ideal (E = 1)")
    ax.axvline(6, color="#bdbdbd", linewidth=1)
    ax.text(6.1, 0.05, "6 núcleos físicos", color=GRIS, fontsize=8)
    estilo_ejes(ax, "Eficiencia vs. número de núcleos", "Hilos / procesos (p)",
                "Eficiencia E(p) = S(p) / p")
    ax.set_xticks(resumen["compartida"]["ps"])
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_RES, "eficiencia.png"))
    plt.close(fig)

    # ---------- Gráfica 4: costo de preparación de la versión distribuida ----------
    r = resumen["distribuida"]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ancho = 0.38
    x = np.arange(len(r["ps"]))
    ax.bar(x - ancho / 2 - 0.01, r["medias"], ancho, color="#f47230", label="Cómputo (30 iteraciones)")
    ax.bar(x + ancho / 2 + 0.01, r["preps"], ancho, color="#bdbdbd",
           label="Preparación (arranque de procesos + reparto de datos)")
    ax.set_xticks(x, [str(p) for p in r["ps"]])
    estilo_ejes(ax, "Memoria distribuida: cómputo vs. sobrecarga de preparación",
                "Procesos (p)", "Tiempo (s)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_RES, "sobrecarga_distribuida.png"))
    plt.close(fig)
    print("Gráficas guardadas en", DIR_RES)


if __name__ == "__main__":
    main()
