"""Arma la tabla de posiciones de un sprint a partir de una recolección.

    python herramientas/calificar_sprint.py herramientas/recolecciones/<fecha_hora>_Sprint1 \\
        Nivel_Intermedio/test_oculto/Sprint1_etiquetas.csv --trabajo Sprint1

Lee <usuario>/<trabajo>/predicciones.csv de cada estudiante (columnas id,<columna>), lo compara
con las etiquetas ocultas y escribe tabla_posiciones.csv en la carpeta de la recolección.

Cada sprint tiene su columna y su métrica (SPRINTS, abajo); --columna y --metrica las cambian:
- Sprint0: columna Churn (0 o 1), F1 de la clase 1; también accuracy, precisión y recall.
- Sprint1: columna label (0 a 9), accuracy.
Los valores válidos son los que aparecen en el archivo de etiquetas.
"""

import argparse
import csv
import math
from pathlib import Path

SPRINTS = {
    "Sprint0": {"columna": "Churn", "metrica": "f1"},
    "Sprint1": {"columna": "label", "metrica": "accuracy"},
}


def leer_columnas(ruta, columna, validos=None):
    """Lee un CSV id,<columna> y devuelve {id: valor como texto}. Lanza ValueError si el formato no sirve."""
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        lector = csv.DictReader(f)
        if not lector.fieldnames or "id" not in lector.fieldnames or columna not in lector.fieldnames:
            raise ValueError(f"faltan las columnas id,{columna}")
        valores = {}
        for fila in lector:
            id_, valor = (fila["id"] or "").strip(), (fila[columna] or "").strip()
            if id_.endswith(".0"):  # 12.0 en vez de 12: lo aceptamos
                id_ = id_[:-2]
            if valor.endswith(".0"):  # 1.0 en vez de 1: lo aceptamos
                valor = valor[:-2]
            if validos is not None and valor not in validos:
                raise ValueError(f"valor {valor!r} en id {id_}: debe ser uno de {', '.join(sorted(validos))}")
            if id_ in valores:
                raise ValueError(f"id {id_} repetido")
            valores[id_] = valor
    return valores


def metricas(verdad, prediccion, metrica):
    aciertos = sum(1 for i, y in verdad.items() if prediccion[i] == y)
    fila = {"accuracy": aciertos / len(verdad)}
    if metrica == "f1":
        vp = sum(1 for i, y in verdad.items() if y == "1" and prediccion[i] == "1")
        fp = sum(1 for i, y in verdad.items() if y != "1" and prediccion[i] == "1")
        fn = sum(1 for i, y in verdad.items() if y == "1" and prediccion[i] != "1")
        precision = vp / (vp + fp) if vp + fp else 0.0
        recall = vp / (vp + fn) if vp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        fila = {"f1": f1, **fila, "precision": precision, "recall": recall}
    return fila


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recoleccion", help="carpeta creada por recolectar_entregas.py")
    parser.add_argument("etiquetas", help="CSV oculto id,<columna> (en test_oculto/, nunca en el repositorio)")
    parser.add_argument("--trabajo", default="Sprint0", help="carpeta del sprint en cada repositorio (Sprint0 por defecto)")
    parser.add_argument("--columna", help="columna de la etiqueta (por defecto, la del sprint en SPRINTS)")
    parser.add_argument("--metrica", choices=["f1", "accuracy"], help="métrica que ordena la tabla (por defecto, la del sprint)")
    args = parser.parse_args()

    config = SPRINTS.get(args.trabajo, {})
    columna = args.columna or config.get("columna")
    metrica = args.metrica or config.get("metrica")
    if not columna or not metrica:
        parser.error(f"{args.trabajo} no está en SPRINTS: indica --columna y --metrica")
    if metrica == "f1" and set(leer_columnas(args.etiquetas, columna).values()) - {"0", "1"}:
        parser.error("F1 necesita etiquetas 0 y 1; para varias clases usa --metrica accuracy")

    raiz = Path(args.recoleccion)
    verdad = leer_columnas(args.etiquetas, columna)
    validos = set(verdad.values())
    tabla, problemas = [], []
    for carpeta in sorted(p for p in raiz.iterdir() if p.is_dir()):
        ruta = carpeta / args.trabajo / "predicciones.csv"
        if not ruta.exists():
            problemas.append((carpeta.name, f"no hay {args.trabajo}/predicciones.csv"))
            continue
        try:
            prediccion = leer_columnas(ruta, columna, validos)
        except (ValueError, UnicodeDecodeError, csv.Error) as err:
            problemas.append((carpeta.name, str(err)))
            continue
        if prediccion.keys() != verdad.keys():
            faltan, sobran = len(verdad.keys() - prediccion.keys()), len(prediccion.keys() - verdad.keys())
            problemas.append((carpeta.name, f"ids distintos a los del conjunto de prueba ({faltan} faltan, {sobran} sobran)"))
            continue
        tabla.append({"usuario": carpeta.name, **metricas(verdad, prediccion, metrica)})

    tabla.sort(key=lambda fila: -fila[metrica])
    nombres = {"f1": "F1", "accuracy": "accuracy", "precision": "precisión", "recall": "recall"}
    columnas = list(tabla[0].keys())[1:] if tabla else list(metricas(verdad, verdad, metrica))
    print(f"{'#':>3}  {'usuario':<24}" + "".join(f"{nombres[c]:>11}" for c in columnas))
    for puesto, fila in enumerate(tabla, 1):
        fila["puesto"] = puesto
        print(f"{puesto:>3}  {fila['usuario']:<24}" + "".join(f"{fila[c]:>11.3f}" for c in columnas))
    for usuario, motivo in problemas:
        print(f"  -  {usuario:<24}sin puntaje: {motivo}")

    if tabla and metrica == "accuracy":
        p = tabla[len(tabla) // 2]["accuracy"]  # la mediana de la tabla, un puntaje típico
        error = math.sqrt(p * (1 - p) / len(verdad))
        print(f"\nCon {len(verdad)} ejemplos, una accuracy de {p:.3f} tiene un error estándar de ±{error:.3f}: "
              f"diferencias menores que {2 * error:.3f} entre dos puestos pueden ser suerte.")

    with open(raiz / "tabla_posiciones.csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["puesto", "usuario", *columnas, "problema"])
        escritor.writeheader()
        for fila in tabla:
            escritor.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})
        for usuario, motivo in problemas:
            escritor.writerow({"usuario": usuario, "problema": motivo})
    print(f"\nTabla guardada en {raiz / 'tabla_posiciones.csv'}")


if __name__ == "__main__":
    main()
