"""Valida el modelo final contra los lotes del productor (src/lotes_productor.csv).

Usa las reglas de prediccion_campo.py: no predice si una ventana fenológica tiene menos de 90% de días
con clima, si el NDVI no cubre la ventana o si falta alguna feature. Predice con el NDVI del departamento
(coherente con el entrenamiento) y, cuando hay NDVI del lote descargado, muestra también ese valor y la
predicción que daría con él, para ver la diferencia.

Correr desde src/:  python validar_productor.py
"""
import json
import joblib
import pandas as pd
from pathlib import Path
from prediccion_campo import calcular_prediccion_campo, PrediccionNoDisponible

RUTA_LOTES = "lotes_productor.csv"
RUTA_NDVI_DIR = Path("ndvi_lotes")
MODELS_DIR = Path("../models/")
RUTA_VENTANAS = "../data/raw/ventanas_fenologicas.csv"
RUTA_MAPA_ZONA_PAS = "mapa_departamento_zona.csv"
RUTA_MAPA_ZONA_MANI = "zona_mani_por_departamento.csv"


def _id5(x):
    return str(int(float(x))).zfill(5)


def main():
    lotes = pd.read_csv(RUTA_LOTES)
    lotes["fecha_siembra"] = pd.to_datetime(lotes["fecha_siembra"])

    modelo_final = joblib.load(MODELS_DIR / "modelo_rendimiento_rf.pkl")
    with open(MODELS_DIR / "features_modelo_rendimiento.json", "r", encoding="utf-8") as f:
        features = json.load(f)

    tabla_te = pd.read_csv(MODELS_DIR / "promedio_rendimiento_departamento_cultivo.csv")
    tabla_te["Departamento_id"] = tabla_te["Departamento_id"].apply(_id5)
    tabla_te = tabla_te.set_index(["Departamento_id", "Cultivo"])["Rinde(qq/Ha)"]
    promedio_global = tabla_te.mean()

    rinde_historico = None
    ruta_hist = MODELS_DIR / "rinde_historico_departamento_cultivo.csv"
    if ruta_hist.exists():
        rinde_historico = pd.read_csv(ruta_hist)
        rinde_historico["Departamento_id"] = rinde_historico["Departamento_id"].apply(_id5)

    df_ventanas = pd.read_csv(RUTA_VENTANAS).drop_duplicates(subset=["cultivo", "zona", "etapa"])
    mapa_zona_pas = pd.read_csv(RUTA_MAPA_ZONA_PAS)
    mapa_zona_pas["departamento_id"] = mapa_zona_pas["departamento_id"].apply(_id5)
    mapa_zona_mani = pd.read_csv(RUTA_MAPA_ZONA_MANI)
    mapa_zona_mani["departamento_id"] = mapa_zona_mani["departamento_id"].apply(_id5)

    resultados = []
    for _, lote in lotes.iterrows():
        lote_id = str(lote["lote_id"])
        archivo_ndvi = RUTA_NDVI_DIR / f"lote_{lote_id}.csv"
        df_ndvi_punto = pd.read_csv(archivo_ndvi, parse_dates=["fecha_media"]) if archivo_ndvi.exists() else None

        anio_inicio = lote["fecha_siembra"].year if lote["fecha_siembra"].month > 6 else lote["fecha_siembra"].year - 1
        campania = f"{anio_inicio}/{anio_inicio + 1}"
        fila = {"lote_id": lote_id, "cultivo": lote["cultivo"], "real": lote["rinde_real_qqha"]}

        argumentos = dict(lat=lote["lat"], lon=lote["lon"], cultivo=lote["cultivo"], campania=campania,
                          fecha_siembra=lote["fecha_siembra"], df_ventanas=df_ventanas, df_ndvi_punto=df_ndvi_punto,
                          modelo_final=modelo_final, features=features, mapa_zona_pas=mapa_zona_pas,
                          mapa_zona_mani=mapa_zona_mani, tabla_target_encoding=tabla_te,
                          promedio_global=promedio_global, rinde_historico=rinde_historico)
        try:
            r = calcular_prediccion_campo(**argumentos, fuente_ndvi="departamento")
        except (PrediccionNoDisponible, ValueError) as e:
            print(f"Lote {lote_id}: NO SE PREDICE -- {e}")
            resultados.append({**fila, "estado": f"sin predicción: {e}"})
            continue

        fila.update({
            "departamento": r["departamento"], "zona": r["zona"],
            "prediccion": round(r["prediccion"], 1),
            "error_abs": round(abs(r["prediccion"] - fila["real"]), 1),
            "error_pct": round(100 * abs(r["prediccion"] - fila["real"]) / fila["real"], 1),
            "ndvi_floracion_depto": round(r["ndvi"]["departamento"]["ndvi_promedio_floracion"], 3),
            "ndvi_llenado_depto": round(r["ndvi"]["departamento"]["ndvi_promedio_llenado"], 3),
            "cobertura_clima": r["cobertura_clima"],
            "estado": "ok",
        })
        if "punto" in r["ndvi"]:
            fila["ndvi_floracion_punto"] = round(r["ndvi"]["punto"]["ndvi_promedio_floracion"], 3)
            fila["ndvi_llenado_punto"] = round(r["ndvi"]["punto"]["ndvi_promedio_llenado"], 3)
            try:
                rp = calcular_prediccion_campo(**argumentos, fuente_ndvi="punto")
                fila["prediccion_ndvi_punto"] = round(rp["prediccion"], 1)
            except (PrediccionNoDisponible, ValueError) as e:
                fila["prediccion_ndvi_punto"] = None
                print(f"Lote {lote_id}: sin predicción con NDVI del punto -- {e}")
        resultados.append(fila)

    df_resultados = pd.DataFrame(resultados)
    ok = df_resultados[df_resultados["estado"] == "ok"] if "estado" in df_resultados else df_resultados.iloc[0:0]
    if ok.empty:
        print("Ningún lote se pudo predecir -- revisá los mensajes de arriba.")
    else:
        columnas = ["lote_id", "cultivo", "departamento", "prediccion", "real", "error_abs",
                    "ndvi_llenado_depto", "ndvi_llenado_punto", "prediccion_ndvi_punto"]
        print(ok[[c for c in columnas if c in ok]].to_string(index=False))
        print()
        print(f"Lotes con predicción: {len(ok)} de {len(df_resultados)}")
        print(f"MAE (NDVI del departamento): {ok['error_abs'].mean():.2f} qq/ha | error % promedio: {ok['error_pct'].mean():.1f}%")
        if "prediccion_ndvi_punto" in ok and ok["prediccion_ndvi_punto"].notna().any():
            con_punto = ok.dropna(subset=["prediccion_ndvi_punto"])
            mae_punto = (con_punto["prediccion_ndvi_punto"] - con_punto["real"]).abs().mean()
            print(f"MAE con NDVI del punto (no comparable con el entrenamiento), {len(con_punto)} lotes: {mae_punto:.2f} qq/ha")

    df_resultados.to_csv("resultados_validacion_productor.csv", index=False)


if __name__ == "__main__":
    main()
