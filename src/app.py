import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import folium
import plotly.express as px
import shap
from streamlit_folium import st_folium
from prediccion_campo import CULTIVO_A_VENTANA, obtener_target_encoding, calcular_fechas_ventana

# La app se corre desde src/ (cd src && streamlit run app.py): todas las rutas son relativas a esa carpeta.
st.set_page_config(page_title="DataSoma — Predicción de rendimiento", layout="wide")

RUTA_GEOJSON = "../data/raw/departamentos_boxes.geojson"
RUTA_DATASET = "../data/processed/dataset_modelo_rendimiento.csv"
RUTA_MODELO = "../models/modelo_rendimiento_rf.pkl"
RUTA_FEATURES = "../models/features_modelo_rendimiento.json"
RUTA_TABLA_TE = "../models/promedio_rendimiento_departamento_cultivo.csv"
# Generados por el notebook 05 (sección 5.14): predicción fuera de muestra de cada fila y métricas de 5.13.9.
RUTA_PREDICCIONES_OOF = "../models/predicciones_oof_rendimiento.csv"
RUTA_METRICAS = "../models/metricas_rendimiento.csv"
RUTA_VALIDACION_PRODUCTOR = "resultados_validacion_productor.csv"

# Track A (precio): en la evaluación corregida del notebook 04 ningún modelo le ganó de forma
# significativa al naive, así que la app muestra el último precio y el rango histórico de
# variación por horizonte (models/rangos_precio.json, generado en la sección 4.10).
RUTA_RANGOS_PRECIO = "../models/rangos_precio.json"
RUTA_ULTIMOS_PRECIOS = "../models/ultimos_precios.json"
HORIZONTES_PRECIO = {"15d": 2, "30d": 4, "60d": 8, "90d": 13}

# nombre técnico de columna -> nombre presentable para gráficos
NOMBRES_PRESENTABLES = {
    "ndvi_promedio_floracion": "NDVI en floración",
    "ndvi_promedio_llenado": "NDVI en llenado",
    "temperatura_media_floracion": "Temperatura media (floración)",
    "temperatura_media_llenado": "Temperatura media (llenado)",
    "precipitacion_total_floracion": "Precipitación (floración)",
    "precipitacion_total_llenado": "Precipitación (llenado)",
    "deficit_hidrico_extremo_floracion": "Días secos consecutivos (floración)",
    "deficit_hidrico_extremo_llenado": "Días secos consecutivos (llenado)",
    "radiacion_solar_promedio_floracion": "Radiación solar (floración)",
    "radiacion_solar_promedio_llenado": "Radiación solar (llenado)",
    "amplitud_termica_floracion": "Amplitud térmica (floración)",
    "amplitud_termica_llenado": "Amplitud térmica (llenado)",
    "estres_termico_floracion": "Estrés térmico (floración)",
    "estres_termico_llenado": "Estrés térmico (llenado)",
    "helada_agro_floracion": "Riesgo de helada (floración)",
    "helada_agro_llenado": "Riesgo de helada (llenado)",
    "depto_target_encoding": "Promedio histórico del departamento",
    "anio_desde_2000": "Año de la campaña (tendencia)",
    "rinde_prom_5_anios_previos": "Rinde promedio de las 5 campañas previas",
}

NOMBRES_REFERENCIAS = {
    "B": "Ref. B: promedio del departamento",
    "C": "Ref. C: promedio del departamento + tendencia",
    "E": "Ref. E: promedio de los últimos 5 años",
}


def nombre_legible(columna):
    """Traduce el nombre técnico de una columna a algo presentable. Las
    dummies de Cultivo_X/Zona_X se arman dinámicamente (son demasiadas
    para tenerlas todas a mano en NOMBRES_PRESENTABLES)."""
    if columna in NOMBRES_PRESENTABLES:
        return NOMBRES_PRESENTABLES[columna]
    if columna.startswith("Cultivo_"):
        return f"Cultivo: {columna.replace('Cultivo_', '').capitalize()}"
    if columna.startswith("Zona_"):
        return f"Zona: {columna.replace('Zona_', '')}"
    return columna


def id5(x):
    return str(int(float(x))).zfill(5)


# ---------- carga (cacheada, se ejecuta una sola vez) ----------

@st.cache_data
def cargar_geojson():
    with open(RUTA_GEOJSON, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_dataset():
    df = pd.read_csv(RUTA_DATASET)
    df["Departamento_id"] = df["Departamento_id"].apply(id5)
    # mismas features de tendencia que el notebook 05 (solo campañas anteriores del mismo departamento y cultivo)
    df["anio_desde_2000"] = df["Anio_Inicio"] - 2000
    piv = df.pivot_table(index=["Departamento_id", "Cultivo"], columns="Anio_Inicio", values="Rinde(qq/Ha)")
    previas = piv.T.shift(1).rolling(5, min_periods=1).mean().T.stack(future_stack=True)
    df = df.join(previas.rename("rinde_prom_5_anios_previos"), on=["Departamento_id", "Cultivo", "Anio_Inicio"])
    return df


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(RUTA_MODELO)
    with open(RUTA_FEATURES, "r", encoding="utf-8") as f:
        features = json.load(f)
    return modelo, features


@st.cache_resource
def cargar_explicador(_modelo):
    # el guion bajo en _modelo le dice a Streamlit que no intente cachear
    # por el contenido del modelo (no es fácil de hashear)
    return shap.TreeExplainer(_modelo)


@st.cache_data
def cargar_tabla_te():
    tabla = pd.read_csv(RUTA_TABLA_TE)
    tabla["Departamento_id"] = tabla["Departamento_id"].apply(id5)
    return tabla.set_index(["Departamento_id", "Cultivo"])["Rinde(qq/Ha)"]


@st.cache_data
def cargar_predicciones_oof():
    oof = pd.read_csv(RUTA_PREDICCIONES_OOF)
    oof["Departamento_id"] = oof["Departamento_id"].apply(id5)
    return oof.set_index(["Departamento_id", "Cultivo", "Campaña"])


@st.cache_data
def cargar_metricas():
    return pd.read_csv(RUTA_METRICAS)


@st.cache_data
def cargar_ventanas():
    return pd.read_csv("../data/raw/ventanas_fenologicas.csv").drop_duplicates(subset=["cultivo", "zona", "etapa"])


@st.cache_data
def cargar_serie_precio(cultivo):
    ruta = f"../data/processed/Precios_{cultivo}_semanal.csv"
    return pd.read_csv(ruta, parse_dates=["Fecha"]).rename(columns={"Precio en USD": "precio"})


@st.cache_data
def cargar_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def construir_fila_prediccion(fila, cultivo, zona, departamento_id, features, tabla_te, promedio_global):
    """Arma la fila que espera el modelo final a partir de una fila del dataset: dummies de Cultivo/Zona,
    target encoding del departamento y features de tendencia (mismo criterio que prediccion_campo.py)."""
    te = obtener_target_encoding(departamento_id, cultivo, tabla_te, promedio_global)
    valores = {}
    for col in features:
        if col.startswith("Cultivo_"):
            valores[col] = 1 if col == f"Cultivo_{cultivo}" else 0
        elif col.startswith("Zona_"):
            valores[col] = 1 if col == f"Zona_{zona}" else 0
        elif col == "depto_target_encoding":
            valores[col] = te
        elif col == "rinde_prom_5_anios_previos":
            valores[col] = te if pd.isna(fila[col]) else fila[col]
        else:
            valores[col] = fila[col]
    return pd.DataFrame([valores])[features]


geojson = cargar_geojson()
df = cargar_dataset()
modelo, features = cargar_modelo()
explicador = cargar_explicador(modelo)
tabla_te = cargar_tabla_te()
promedio_global = tabla_te.mean()
df_ventanas = cargar_ventanas()
oof = cargar_predicciones_oof()
metricas = cargar_metricas()
nombre_a_id = {f["properties"]["nombre"]: f["properties"]["id"] for f in geojson["features"]}


# ---------- pestañas ----------

tab_prediccion, tab_precio, tab_metricas = st.tabs(["🌾 Rendimiento", "💰 Precio", "📊 Métricas y limitaciones"])

with tab_prediccion:
    st.title("Predicción de rendimiento por departamento")

    col_sel, col_mapa = st.columns([1, 2])

    with col_sel:
        departamento_nombre = st.selectbox("Departamento", sorted(nombre_a_id.keys()))
        departamento_id = nombre_a_id[departamento_nombre]

        cultivos_disponibles = sorted(df[df["Departamento_id"] == departamento_id]["Cultivo"].unique())
        if not cultivos_disponibles:
            st.warning("Este departamento no tiene datos de ningún cultivo en el dataset.")
            st.stop()
        cultivo = st.selectbox("Cultivo", cultivos_disponibles, format_func=lambda c: c.capitalize())

        campanias_disponibles = sorted(
            df[(df["Departamento_id"] == departamento_id) & (df["Cultivo"] == cultivo)]["Campaña"].unique(),
            reverse=True,
        )
        campania = st.selectbox("Campaña", campanias_disponibles)

    with col_mapa:
        centro = next(f["properties"]["centroide"] for f in geojson["features"] if f["properties"]["id"] == departamento_id)
        # tiles="OpenStreetMap" -- gratis, sin API key.
        mapa = folium.Map(location=[centro["lat"], centro["lon"]], zoom_start=7, tiles="OpenStreetMap")

        def estilo(feature):
            seleccionado = feature["properties"]["id"] == departamento_id
            return {
                "fillColor": "#2ca25f" if seleccionado else "#a1d99b",
                "color": "#005824" if seleccionado else "#74c476",
                "weight": 3 if seleccionado else 1,
                "fillOpacity": 0.7 if seleccionado else 0.2,
            }

        folium.GeoJson(geojson, style_function=estilo,
                       tooltip=folium.GeoJsonTooltip(fields=["nombre"])).add_to(mapa)
        st_folium(mapa, width=700, height=450, returned_objects=[])

    st.divider()

    fila = df[(df["Departamento_id"] == departamento_id) & (df["Cultivo"] == cultivo) & (df["Campaña"] == campania)]

    if fila.empty:
        st.warning("No hay datos para esta combinación.")
    else:
        fila = fila.iloc[0]
        zona = fila["Zona"]
        real = fila["Rinde(qq/Ha)"]

        # Predicción fuera de muestra: walk-forward (entrenado solo con campañas anteriores); para campañas
        # anteriores a 2010/11, que no tienen walk-forward, la de GroupKFold (el modelo no vio esa campaña,
        # pero sí campañas posteriores).
        clave = (departamento_id, cultivo, campania)
        prediccion, origen = None, None
        if clave in oof.index:
            registro = oof.loc[clave]
            if pd.notna(registro["prediccion_walk_forward"]):
                prediccion, origen = registro["prediccion_walk_forward"], "walk_forward"
            elif pd.notna(registro["prediccion_groupkfold"]):
                prediccion, origen = registro["prediccion_groupkfold"], "groupkfold"

        cultivo_ventana = CULTIVO_A_VENTANA[cultivo]
        ventana_floracion = df_ventanas[
            (df_ventanas["cultivo"] == cultivo_ventana) &
            (df_ventanas["zona"] == zona) &
            (df_ventanas["etapa"] == "floracion")
        ]
        if not ventana_floracion.empty:
            fecha_inicio_floracion, _ = calcular_fechas_ventana(ventana_floracion.iloc[0], int(fila["Anio_Inicio"]))
            st.caption(f"📅 Inicio estimado de floración: {fecha_inicio_floracion.strftime('%d/%m/%Y')} "
                       f"(calendario fenológico de {zona} para {cultivo.capitalize()} — no es una fecha de "
                       f"siembra observada, el dataset no tiene ese dato)")

        if prediccion is None:
            st.warning("No hay predicción fuera de muestra guardada para esta combinación.")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Predicción del modelo", f"{prediccion:.1f} qq/ha")
            col2.metric("Rendimiento real", f"{real:.1f} qq/ha")
            col3.metric("Error", f"{abs(prediccion - real):.1f} qq/ha", f"{100*abs(prediccion-real)/real:.1f}%")
            st.info("Predicción fuera de muestra: el modelo no vio esta campaña al entrenar.")
            if origen == "walk_forward":
                st.caption("Validación walk-forward: el modelo se entrenó solo con las campañas anteriores a esta, "
                           "igual que si se hubiera predicho en su momento.")
            else:
                st.caption("Esta campaña es anterior a 2010/11 y no tiene predicción walk-forward (habría muy pocas "
                           "campañas previas para entrenar). Se muestra la de GroupKFold por campaña: el modelo no vio "
                           "esta campaña, pero sí campañas posteriores, así que el error puede ser algo menor que en "
                           "un pronóstico real.")

        st.subheader("Qué variables pesan en el modelo final para esta combinación")
        st.caption("Explicación con el modelo final (entrenado con todas las campañas, incluida esta). Sirve para "
                   "ver qué variables mueven la predicción, no para medir el error: para eso está la predicción "
                   "fuera de muestra de arriba.")
        X = construir_fila_prediccion(fila, cultivo, zona, departamento_id, features, tabla_te, promedio_global)
        shap_values = explicador.shap_values(X)[0]
        serie_shap = pd.Series(shap_values, index=features)
        top8 = serie_shap.reindex(serie_shap.abs().sort_values(ascending=True).tail(8).index)
        top8.index = [nombre_legible(c) for c in top8.index]

        etiqueta_direccion = ["Sube la predicción" if v > 0 else "Baja la predicción" for v in top8.values]
        fig = px.bar(
            top8, orientation="h", color=etiqueta_direccion,
            color_discrete_map={"Sube la predicción": "#2ca25f", "Baja la predicción": "#de2d26"},
            labels={"value": "Impacto en qq/ha", "index": ""},
        )
        fig.update_layout(yaxis_title="", xaxis_title="Impacto en la predicción (qq/ha)", legend_title="")
        st.plotly_chart(fig, width="stretch")


with tab_precio:
    st.title("Precio: último valor y rango de riesgo")
    st.caption("Precio pizarra de Rosario en USD por tonelada (dólar oficial, divisa compra BNA), promedio semanal.")

    cultivo_precio = st.selectbox("Cultivo", ["girasol", "maiz", "soja", "trigo"], format_func=lambda c: c.capitalize())
    serie = cargar_serie_precio(cultivo_precio)
    rangos = cargar_json(RUTA_RANGOS_PRECIO)[cultivo_precio]
    ultimo = cargar_json(RUTA_ULTIMOS_PRECIOS)[cultivo_precio]
    precio_actual = float(ultimo["precio_usd_tn"])
    fecha_dato = pd.Timestamp(ultimo["semana"])

    st.metric(f"Último precio (semana del {fecha_dato.strftime('%d/%m/%Y')})", f"USD {precio_actual:.2f} por tn")

    fecha_real = pd.Timestamp(ultimo["ultima_cotizacion_real"])
    if (fecha_dato - fecha_real).days > 14:
        st.warning(f"{cultivo_precio.capitalize()} no cotiza en Rosario desde el {fecha_real.strftime('%d/%m/%Y')}: "
                   f"el último precio es esa cotización ({format(ultimo['precio_ars_ultima_cotizacion'], ',.0f').replace(',', '.')} ARS/tn) "
                   f"completada hacia adelante y convertida con el dólar de cada semana.")

    filas = []
    for horizonte, semanas in HORIZONTES_PRECIO.items():
        r = rangos[horizonte]
        filas.append({
            "Horizonte": horizonte.replace("d", " días"),
            "Escenario bajo (USD/tn)": round(precio_actual * r["p10_ratio"], 1),
            "Precio actual (USD/tn)": round(precio_actual, 1),
            "Escenario alto (USD/tn)": round(precio_actual * r["p90_ratio"], 1),
            "Error promedio del naive (%)": r["mape_naive_pct"],
        })
    st.dataframe(pd.DataFrame(filas), width="stretch", hide_index=True)
    st.info(
        "8 de cada 10 veces desde 2010, el precio terminó dentro del rango entre el escenario bajo y el alto "
        "para ese horizonte (percentiles 10 y 90 del cambio histórico). El rango no indica para qué lado se va "
        "a mover: en la evaluación del notebook 04, ningún modelo (regresión lineal, Random Forest, XGBoost, "
        "Prophet), ni siquiera con variables de Chicago, dólar y retenciones, le ganó de forma significativa a "
        "suponer que el precio no cambia."
    )

    historia = serie[serie["Fecha"] >= fecha_dato - pd.Timedelta(weeks=104)]
    futuro = pd.DataFrame(
        [{"Fecha": fecha_dato, "bajo": precio_actual, "alto": precio_actual}] +
        [{"Fecha": fecha_dato + pd.Timedelta(weeks=s), "bajo": precio_actual * rangos[h]["p10_ratio"],
          "alto": precio_actual * rangos[h]["p90_ratio"]} for h, s in HORIZONTES_PRECIO.items()]
    )
    fig = px.line(historia, x="Fecha", y="precio", labels={"precio": "USD/tn", "Fecha": ""})
    fig.add_scatter(x=futuro["Fecha"], y=futuro["alto"], mode="lines", line=dict(dash="dot"), name="Escenario alto")
    fig.add_scatter(x=futuro["Fecha"], y=futuro["bajo"], mode="lines", line=dict(dash="dot"), name="Escenario bajo")
    st.plotly_chart(fig, width="stretch")


with tab_metricas:
    st.header("Qué tan bien funciona el modelo")

    st.subheader("Pronóstico (walk-forward): cada campaña de 2010/11 a 2024/25 predicha solo con las anteriores")
    st.caption("Es la validación que dice si el modelo sirve para predecir la próxima campaña. MAE en qq/ha.")

    def tabla_validacion(nombre_validacion):
        m = metricas[metricas["validacion"] == nombre_validacion]
        modelo_m = m[m["modelo"] == "Modelo final"].set_index("cultivo")
        tabla = pd.DataFrame({"MAE modelo": modelo_m["mae"], "R² modelo": modelo_m["r2"]})
        refs = [r for r in NOMBRES_REFERENCIAS if (m["modelo"] == f"Ref. {r}").any()]
        for r in refs:
            tabla[NOMBRES_REFERENCIAS[r]] = m[m["modelo"] == f"Ref. {r}"].set_index("cultivo")["mae"]
        mejor_ref = tabla[[NOMBRES_REFERENCIAS[r] for r in refs]].min(axis=1)
        tabla["Mejora vs. mejor referencia (%)"] = 100 * (mejor_ref - tabla["MAE modelo"]) / mejor_ref
        tabla["MAE ≤ 5 qq/ha"] = tabla["MAE modelo"].apply(lambda x: "✅" if x <= 5 else "❌")
        tabla["R² ≥ 0,65"] = tabla["R² modelo"].apply(lambda x: "✅" if x >= 0.65 else "❌")
        tabla["Mejora ≥ 20%"] = tabla["Mejora vs. mejor referencia (%)"].apply(lambda x: "✅" if x >= 20 else "❌")
        return tabla.reset_index().rename(columns={"cultivo": "Cultivo"}).round(2)

    st.dataframe(tabla_validacion("Pronóstico (walk-forward)"), width="stretch", hide_index=True)
    with st.expander("Interpolación (GroupKFold por campaña)"):
        st.caption("Cada campaña se predice con un modelo entrenado con las demás, incluidas campañas posteriores. "
                   "Mide qué tan bien se completa una campaña faltante, no qué tan bien se predice la próxima.")
        st.dataframe(tabla_validacion("Interpolación (GroupKFold por campaña)"), width="stretch", hide_index=True)
    st.caption("Las referencias son reglas simples sin clima ni NDVI: el promedio histórico del departamento (B), "
               "el mismo promedio más una tendencia lineal por cultivo (C) y el promedio de las últimas 5 campañas "
               "del departamento (E). El criterio de mejora ≥ 20% se mide contra la mejor de ellas.")

    st.divider()

    st.subheader("La limitación real: campos dentro de un mismo departamento")
    if Path(RUTA_VALIDACION_PRODUCTOR).exists():
        val = pd.read_csv(RUTA_VALIDACION_PRODUCTOR)
        if "estado" in val.columns:
            val = val[val["estado"] == "ok"]
        maiz = val[val["cultivo"] == "maíz"]
        if len(maiz) >= 3:
            col1, col2 = st.columns(2)
            col1.metric(f"Desvío real del rinde entre {len(maiz)} lotes de maíz de un productor", f"{maiz['real'].std():.1f} qq/ha")
            col2.metric("Desvío de las predicciones del modelo para esos lotes", f"{maiz['prediccion'].std():.1f} qq/ha")

    st.markdown("""
    El modelo predice bien el **nivel típico de un departamento** — no diferencia
    bien un campo excepcional de uno mediocre dentro de ese mismo departamento,
    porque nunca vio ejemplos de rendimiento a nivel de lote individual
    durante el entrenamiento, solo promedios de departamento.

    La agronomía ya tiene una respuesta aproximada de cuánto de esa
    diferencia es alcanzable con datos de clima y suelo: **el suelo, el
    clima y la geografía explican entre 60% y 70% del rendimiento en años
    climáticamente normales** — ese es el techo que buscamos alcanzar con
    más datos reales. El 30-40% restante depende del manejo del productor,
    y ningún dato satelital lo puede capturar.
    """)

    st.divider()
    st.subheader("¿Sos productor y querés ayudar a cerrar esa brecha?")
    st.markdown("""
    Buscamos productores dispuestos a compartir el rendimiento histórico
    de sus campos (varias campañas del mismo lote, idealmente con mapa de
    rinde de cosechadora) para mejorar la precisión del modelo a nivel de
    campo individual. Es solo para testeo interno — no se publica ni se
    comparte con nadie.
    """)
