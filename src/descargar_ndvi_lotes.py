"""Descarga de AppEEARS el NDVI de los lotes cuyos requests ya se enviaron con enviar_ndvi_lotes.py.

Las funciones de NDVI, clima y predicción viven en prediccion_campo.py (antes este archivo tenía una
copia vieja de todas ellas, incluida calcular_prediccion_campo, que ya no se usaba).
"""
import json
import getpass
import requests
from pathlib import Path
from prediccion_campo import API, descargar_ndvi_punto


def main():
    """Descarga los resultados de los requests ya enviados para cada lote."""
    ruta_ids = Path("ndvi_lotes_task_ids.json")
    ruta_salida = Path("ndvi_lotes")

    if not ruta_ids.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta_ids}. Ejecutá primero enviar_ndvi_lotes.py."
        )

    with ruta_ids.open("r", encoding="utf-8") as archivo:
        task_ids = json.load(archivo)

    usuario = input("Usuario Earthdata Login: ")
    contrasena = getpass.getpass("Contraseña: ")
    respuesta = requests.post(
        f"{API}login", auth=(usuario, contrasena), timeout=120
    )
    respuesta.raise_for_status()
    token = respuesta.json()["token"]
    ruta_salida.mkdir(exist_ok=True)

    descargados = 0
    pendientes = 0
    for lote_id, task_id in task_ids.items():
        ruta_csv = ruta_salida / f"lote_{lote_id}.csv"
        if ruta_csv.exists():
            print(f"Lote {lote_id}: ya descargado, salteando.")
            descargados += 1
            continue

        df_ndvi = descargar_ndvi_punto(task_id, token)
        if df_ndvi is None:
            pendientes += 1
            continue

        df_ndvi.to_csv(ruta_csv, index=False)
        descargados += 1
        print(f"Lote {lote_id}: resultado guardado en {ruta_csv}.")

    print(
        f"\nDescargados: {descargados} | Pendientes: {pendientes} "
        f"| Total: {len(task_ids)}."
    )


if __name__ == "__main__":
    main()

