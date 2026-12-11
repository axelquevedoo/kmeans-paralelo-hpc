"""
Registra las especificaciones del equipo de cómputo en resultados/especificaciones_equipo.md.

Uso:  python -m experimentos.especificaciones_equipo
"""
import os
import platform
import sys

import numba
import numpy as np
import psutil

DIR_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados")


def nombre_cpu():
    if sys.platform == "win32":
        import winreg
        clave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(clave, "ProcessorNameString")[0].strip()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for linea in f:
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    return platform.processor() or "desconocido"


def nombre_so():
    # platform.release() reporta "10" también en Windows 11 (build >= 22000)
    if sys.platform == "win32" and int(platform.version().split(".")[-1]) >= 22000:
        return f"Windows 11 ({platform.version()})"
    return f"{platform.system()} {platform.release()} ({platform.version()})"


def main():
    frec = psutil.cpu_freq()
    lineas = [
        "# Especificaciones del equipo de cómputo",
        "",
        "| Componente | Valor |",
        "|---|---|",
        f"| CPU | {nombre_cpu()} |",
        f"| Núcleos físicos | {psutil.cpu_count(logical=False)} |",
        f"| Hilos lógicos (SMT) | {psutil.cpu_count(logical=True)} |",
        f"| Frecuencia base / máx. reportada | {frec.current:.0f} MHz / {frec.max:.0f} MHz |" if frec else "| Frecuencia | n/d |",
        f"| RAM total | {psutil.virtual_memory().total / 2**30:.1f} GiB |",
        "| GPU | No se usó (proyecto 100 % CPU) |",
        f"| Sistema operativo | {nombre_so()} |",
        f"| Python | {platform.python_version()} |",
        f"| NumPy | {np.__version__} |",
        f"| Numba | {numba.__version__} (capa de hilos: {numba.config.THREADING_LAYER}) |",
    ]
    texto = "\n".join(lineas) + "\n"
    os.makedirs(DIR_RES, exist_ok=True)
    with open(os.path.join(DIR_RES, "especificaciones_equipo.md"), "w", encoding="utf-8") as f:
        f.write(texto)
    print(texto)


if __name__ == "__main__":
    main()
