"""
Ejecuta todo el flujo: especificaciones -> correctitud -> experimentos -> análisis.

Uso:  python -m experimentos.ejecutar_todo
"""
from experimentos import (especificaciones_equipo, verificar_correctitud,
                          ejecutar_experimentos, analizar_resultados)

if __name__ == "__main__":
    print("=== 1/4 Especificaciones del equipo ===")
    especificaciones_equipo.main()
    print("=== 2/4 Verificación de correctitud ===")
    if verificar_correctitud.main() != 0:
        raise SystemExit("La verificación de correctitud falló; no se continúa.")
    print("=== 3/4 Experimentos de rendimiento ===")
    ejecutar_experimentos.main()
    print("=== 4/4 Análisis y gráficas ===")
    analizar_resultados.main()
