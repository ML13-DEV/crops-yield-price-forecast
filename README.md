# Crop Yield & Price Forecasting — Argentina

A personal forecasting project that predicts **crop yield** (qq/ha) and explores **commodity price** forecasting for Argentina's main crops, at **department-level resolution** (158 real department polygons — not approximate zones).

> Built with the **CRISP-DM** methodology, using public and official data sources: MAGyP, NASA POWER, NASA AppEEARS/MODIS, georef-ar-api and the Rosario grain exchange.

---

## Table of Contents

- [Motivation](#motivation)
- [Demo](#demo)
- [Crops and geographic resolution](#crops-and-geographic-resolution)
- [Data sources](#data-sources)
- [Methodology](#methodology)
- [Final model and metrics](#final-model-and-metrics)
- [Field-level validation (limitations)](#field-level-validation-limitations)
- [Price forecasting (Track A)](#price-forecasting-track-a)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Predicting a single field](#predicting-a-single-field)
- [Next steps](#next-steps)
- [Author](#author)

---

## Motivation

Argentina is one of the world's largest agricultural producers and exporters, yet many sowing, commercialization and risk-hedging decisions are still made with information fragmented at the province or broad-zone level. This project estimates expected crop yield **at the department level**, combining historical production data with climate and satellite vegetation variables, aiming to build a decision-support tool for both producers and sector analysts.

## Demo

The interactive app (Streamlit) allows you to:
- Select a department, crop and campaign on a map with all 158 real department polygons.
- Compare the model's **out-of-sample** prediction for that campaign against the real reported yield. From 2010/11 on, the prediction comes from a model trained only on earlier campaigns (walk-forward); before 2010/11, from GroupKFold by campaign. The model never saw the campaign it is predicting.
- Understand **which variables drive the final model's prediction** (SHAP).
- See the latest grain price and its historical risk range at 15, 30, 60 and 90 days (the price module found no model that beats a naive forecast; see below).
- Review metrics in both validations, next to simple reference rules, and the **model's limitations**, including a call-to-action for producers to contribute real field-level data.

```bash
cd src
streamlit run app.py
```

The app uses paths relative to `src/`, so it has to be started from that folder. It needs files that are **not versioned** (see [Installation and usage](#installation-and-usage)): `data/processed/` and `models/*.pkl`.

## Crops and geographic resolution

| Crop | Treatment |
|---|---|
| Soybean 1st (Soja 1ra) | Treated as its own category (not merged with 2nd-season soybean) |
| Soybean 2nd (Soja 2da) | Treated as its own category |
| Corn (Maíz) | — |
| Wheat (Trigo) | — |
| Sunflower (Girasol) | — |
| Peanut (Maní) | Added as a 6th crop, with its own sub-zoning (West / Core / East) within Córdoba's peanut belt |

The model's geographic unit is the **department**: 158 official polygons (not bounding boxes), selected by cumulative sown-area coverage (~95% of national sown area, 2015–2024, across all six crops). 157 of them have yield records in the modeling dataset.

## Data sources

| Source | Use | Detail |
|---|---|---|
| **MAGyP** — `estimaciones-agricolas` | Target (real yield) | Sown/harvested area, production and yield by department, crop and campaign |
| **NASA POWER** (`point` API) | Climate | Precipitation, temperature (mean/max/min), solar radiation, relative humidity — daily series per department centroid, 2000–present |
| **NASA AppEEARS / MODIS (MOD13Q1.061)** | Vegetation | NDVI and pixel reliability, aggregated by department over key phenological windows |
| **georef-ar-api** (`datos.gob.ar`) | Geometry | Official Argentine department polygons for exact spatial resolution and point-in-polygon lookups |
| **NOAA CPC** — Oceanic Niño Index | Evaluated and discarded | Tested as a climate feature (El Niño/La Niña); added no net value to the final model (see below) |

Price data sources are listed in [Price forecasting (Track A)](#price-forecasting-track-a).

## Methodology

Built under **CRISP-DM**:

1. **Business understanding**: estimate agricultural yield at department-level resolution to support decisions by producers and analysts.
2. **Data understanding & preparation**: cleaning and unifying the MAGyP dataset (`kg/ha → qq/ha` conversion, lost-area handling, department ID normalization), downloading and validating climate (158 departments × 6 parameters × 26+ years) and NDVI (158 departments × crop-specific phenological windows).
3. **Feature engineering**:
   - Crop- and sub-zone-specific phenological windows (flowering, grain filling) — including a dedicated peanut zoning built with guidance from an agronomist consulted for the project.
   - Thermal and water stress variables calculated **conditionally per crop** (different thresholds for corn, soybean, sunflower and wheat). A window without climate data is left as missing, not as zero.
   - **Department × crop target encoding** (`depto_target_encoding`): historical average yield, recomputed inside every training fold through a custom scikit-learn transformer in a `Pipeline`.
   - **Trend features**: campaign year (`anio_desde_2000`) and the department's average yield over the 5 previous campaigns (`rinde_prom_5_anios_previos`). A Random Forest cannot extrapolate the upward yield trend on its own.
4. **Modeling**: Random Forest. Hyperparameters are tuned without touching the folds used to report results (nested search for GroupKFold, separate earlier campaigns for walk-forward).
5. **Evaluation**: two separate validations — **interpolation** (GroupKFold by campaign: each campaign is predicted by a model that saw earlier *and later* campaigns) and **forecasting** (walk-forward: each campaign from 2010/11 to 2024/25 is predicted by a model trained only on earlier ones). The model is compared against simple rules that only use the department's own yield history, not only against a zone average. An ENSO/ONI climate index was tested in a 2×2 ablation (with/without target encoding × with/without ONI) and dropped: it added no net value.
6. **Deployment**: serialized model (`.pkl`) + a point-level (single-field) prediction script, consumed by the Streamlit demo.

## Final model and metrics

**Final model:** a Random Forest with these inputs:
- crop and zone dummies;
- department × crop target encoding;
- the two trend features;
- climate and NDVI over two phenological windows (flowering and grain filling);
- no ENSO/ONI index.

Hyperparameters: 200 trees, `max_depth=15`, `min_samples_leaf=5`, `min_samples_split=10`, `max_features='sqrt'`. They were chosen in walk-forward on campaigns 2005/06–2014/15. Details are in notebook 05, sections 5.13.6–5.14.

**Simple reference rules.** Each is computed only with the training data of each fold or step:

| Ref. | Rule |
|---|---|
| A | Zone × crop average (the previous baseline) |
| B | Department × crop average |
| C | B plus a linear trend per crop |
| E | Department average over the 5 previous campaigns (walk-forward only) |

In walk-forward, B and C use only earlier campaigns.

**Forecasting (walk-forward, campaigns 2010/11–2024/25).** This is the figure that says how the model would do on the next campaign. MAE in qq/ha; the last column is the MAE improvement over the best reference for that crop.

| Crop | Model MAE | R² | Ref. B | Ref. C | Ref. E | vs. best ref. |
|---|---|---|---|---|---|---|
| Global | 5.53 | 0.86 | 6.71 | 6.44 | 6.34 | +12.73% |
| Sunflower | 3.10 | 0.39 | 3.47 | 3.20 | 3.13 | +1.05% |
| Peanut | 4.87 | 0.11 | 6.42 | 5.07 | 4.80 | −1.35% |
| Corn | 9.93 | 0.58 | 12.63 | 11.93 | 11.76 | +15.56% |
| Soybean 1st | 4.54 | 0.55 | 5.47 | 5.25 | 5.26 | +13.61% |
| Soybean 2nd | 4.44 | 0.41 | 5.28 | 5.33 | 5.33 | +15.82% |
| Wheat | 5.25 | 0.69 | 6.14 | 5.98 | 5.74 | +8.54% |

**Interpolation (GroupKFold by campaign, 5 folds, all 25 campaigns).** Hyperparameters were tuned in a nested search inside each outer fold.

| Crop | Model MAE | R² | Ref. B | Ref. C | vs. best ref. |
|---|---|---|---|---|---|
| Global | 5.34 | 0.87 | 6.32 | 6.12 | +12.66% |
| Sunflower | 3.10 | 0.45 | 3.26 | 3.10 | −0.01% |
| Peanut | 4.42 | 0.46 | 5.81 | 4.03 | −9.59% |
| Corn | 9.65 | 0.649 | 12.01 | 11.52 | +16.16% |
| Soybean 1st | 4.34 | 0.57 | 5.05 | 4.93 | +12.04% |
| Soybean 2nd | 4.13 | 0.46 | 4.87 | 4.86 | +15.12% |
| Wheat | 5.12 | 0.68 | 5.90 | 5.75 | +10.94% |

**Success criteria** (set in notebook 01):

| Criterion | Met | Not met |
|---|---|---|
| MAE ≤ 5 qq/ha | Sunflower, peanut, soybean 1st and 2nd, in both validations | Wheat (5.12 / 5.25), corn (9.65 / 9.93) |
| R² ≥ 0.65 | Wheat, in both validations | Corn (0.649 interpolation, 0.58 forecasting) and the other crops |
| MAE at least 20% below the best simple reference | **No crop, in either validation** | Best cases: corn 16.16% (interpolation), soybean 2nd 15.82% (forecasting) |

The third criterion used to be measured against the zone average (Ref. A), and on that basis corn and soybean 1st met it. Against rules that use the department's own yield history, no crop does. For sunflower and peanut, climate and NDVI add nothing over that history: the model ties with or loses to the best simple rule.

**Effect of the trend features.** Measured in walk-forward with the previous version's hyperparameters:
- global MAE goes from 6.08 to 5.73;
- the mean absolute campaign bias goes from 3.20 to 2.30 qq/ha;
- without them, the model under-predicted 14 of the 15 forecast campaigns;
- the cost: drought years (2017/18, 2022/23) are over-predicted more.

The global R² is inflated because it mixes crops with very different yield scales. Evaluate per crop.

## Field-level validation (limitations)

The final model was also checked with `src/validar_productor.py` on a small set of real fields from one producer, from a campaign the model never saw. That data is private and is not part of this repository: to run the script, place your own `src/lotes_productor.csv` (columns `lote_id, lat, lon, cultivo, fecha_siembra, rinde_real_qqha`).

What the check showed, without the producer's figures:

- **Coverage:** peanut fields outside the filtered peanut belt get no prediction, and the script says why.
- **Bias:** the model under-predicts every field. Those fields yield well above their department's history, and the model predicts close to department level.
- **Variance compression:** the spread of the predictions across fields of the same department is several times smaller than the real spread. The model only sees department-level climate and NDVI, so it cannot tell fields of the same department apart.
- **Department history:** it helps; the comparison model without it (`modelo_rendimiento_rf_sin_TE.pkl`, run by `src/comparar_te.py`) does worse on these fields.
- **Field pixel NDVI:** using the field's own MODIS pixel (`fuente_ndvi="punto"`) does not help. The model was trained on department-average NDVI over all land covers, so pixel values are not comparable.
- **Fixed windows:** phenological windows are fixed per zone and crop and do not move with the sowing date. Two corn fields in the same department, one sown in October and one in late December, get the same prediction.

A handful of fields from a single producer is not enough to measure field-level error. It shows the model's limits: it estimates the expected yield of a department, not of a specific field.

## Price forecasting (Track A)

**Goal:** forecast Rosario spot prices (*pizarra*, in USD/t at the official exchange rate) for soybean, corn, wheat and sunflower at 15, 30, 60 and 90 days.

**Evaluation:** walk-forward backtest on weekly prices from 2010, with a cut every 13 weeks (68 per crop; 67 at 90 days). At each cut the models only see information available at that date, they are trained only on rows whose target was already known, and every model (including the naive one) is scored on the same error: the absolute percentage error at t + h. Differences against the naive forecast are tested with Diebold-Mariano (Newey-West variance).

**Models compared:** naive (last known price), Prophet, linear regression, Random Forest and XGBoost on the price return, with 10 autoregressive features.

**Result: no model beats the naive forecast.** Prophet, Random Forest and XGBoost are worse in every crop and horizon. Linear regression is sometimes slightly better (soybean and wheat at every horizon, corn at 60-90 days), but never significantly; a denser check with weekly cuts (~870 per horizon) shows the naive forecast is significantly *better* at 15-30 days for corn and sunflower, and at 15 days for wheat.

**More variables did not help either.** Two extra rounds were tested with model selection on 2012-2019 and validation on 2020-2026 (`src/precios/experimento_features.py`, results in `reports/precios/`):

1. Own-series and market features: longer lags and returns, distance to the 52-week mean, volatility, seasonality, other crops' returns, official exchange rate, ONI.
2. External features: CBOT futures (soybean, corn, wheat), the Rosario/CBOT "capture" ratio net of export duties, export-duty rates and the official/parallel exchange-rate gap.

Adding variables made models worse in almost every case (they fit noise), and no configuration chosen on 2012-2019 beat the naive forecast significantly on 2020-2026. The local price already reflects Chicago, the exchange rate and export duties within the same week.

**What the project delivers instead** is a risk measure: the 10th-90th percentile range of the historical price change for each horizon (`models/rangos_precio.json`). On average the price moved about 3.4-3.7% in 15 days and 10.4-12.1% in 90 days, up or down.

| Crop | Naive MAPE 15 days | Naive MAPE 90 days |
|---|---|---|
| Sunflower | 3.5% | 11.2% |
| Corn | 3.7% | 11.4% |
| Soybean | 3.4% | 10.4% |
| Wheat | 3.4% | 12.1% |

> **Data fix (Dec 2026):** the price files of each crop are read in alphabetical order of file name, which is not chronological for sunflower, corn and wheat. Notebook 02 now sorts by date and drops repeated dates before forward-filling "no quote" (S/C) days. Before the fix, a few sunflower days were filled with prices from other years (weeks of 167 and 620 USD/t); corn, soybean and wheat values did not change.
>
> **Known artifact, not fixed:** S/C days are forward-filled in pesos and then converted with each day's exchange rate. Sunflower had no quote from mid-November to 28 December 2023, so the last peso price was carried across the 13 December 2023 devaluation and the weeks of 17 and 24 December 2023 show 212 and 144 USD/t. Fixing it means forward-filling in dollars, which changes how the whole series is built. The same mechanism applies to sunflower since its last quote on 13 October 2026: the app shows that date next to the price.

**Price data sources**

| Source | Use | Notes |
|---|---|---|
| Cámara Arbitral de Cereales de Rosario (CAC) | Daily *pizarra* prices in ARS/t | `data/raw/precios_cultivos/` |
| Banco Nación, via Errepar | Official exchange rate (divisa compra) | `data/raw/cotizaciones_dolar.xlsx` |
| investing.com | CBOT futures (ZS, ZC, ZW), daily | **Not versioned** (`data/raw/externos/cbot/` is git-ignored): download "Historical Data" from investing.com |
| [hacecuentas.com](https://hacecuentas.com) | Parallel ("blue") exchange rate since 2011 | Data by hacecuentas.com, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); stored in `data/raw/externos/dolar_blue_historico.csv` |
| Official decrees and press | Export-duty rates since 2002 | `data/raw/externos/retenciones_cambios.csv`; rows marked `confianza = baja` are unconfirmed |

To update prices: add the new CAC files to each crop folder and the new exchange-rate rows to `cotizaciones_dolar.xlsx`, then run

```bash
python src/precios/construir_desde_raw.py data/raw/precios_cultivos data/raw/cotizaciones_dolar.xlsx data/processed
```

which rebuilds the daily and weekly series (same files as notebooks 02/03), and re-run notebook 04 section 4.10 to refresh `models/ultimos_precios.json` and `models/rangos_precio.json`.

## Repository structure

```
crops-yield-price-forecast/
├── data/
│   ├── raw/
│   │   ├── clima_departamentos/          # clima_{depto_id}.csv (NASA POWER, git-ignored)
│   │   ├── ndvi_departamentos/           # NDVI + pixel_reliability (AppEEARS, git-ignored)
│   │   ├── estimaciones-agricolas-*.csv  # MAGyP dataset
│   │   ├── departamentos_boxes.geojson   # 158 filtered departments
│   │   ├── ventanas_fenologicas.csv
│   │   ├── oni.ascii.txt                 # NOAA CPC (evaluated, not used in prod.)
│   │   ├── precios_cultivos/             # CAC pizarra prices, one folder per crop
│   │   ├── cotizaciones_dolar.xlsx       # official exchange rate
│   │   └── externos/                     # CBOT (git-ignored), blue dollar, export duties
│   └── processed/                        # generated by notebooks 02-03 (git-ignored)
├── models/
│   ├── modelo_rendimiento_rf.pkl                       # final yield model (git-ignored)
│   ├── modelo_rendimiento_rf_sin_TE.pkl                # comparison model without department history (git-ignored)
│   ├── features_modelo_rendimiento.json
│   ├── features_sin_TE.json
│   ├── promedio_rendimiento_departamento_cultivo.csv   # target-encoding table
│   ├── rinde_historico_departamento_cultivo.csv        # yield history, for the 5-campaign average
│   ├── predicciones_oof_rendimiento.csv                # out-of-sample prediction of every row (app)
│   ├── metricas_rendimiento.csv                        # metrics in both validations (app)
│   ├── ultimos_precios.json                            # last weekly price per crop
│   └── rangos_precio.json                              # historical risk ranges per horizon
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_data_understanding.ipynb   # data cleaning and unification
│   ├── 03_data_preparation.ipynb     # feature engineering (climate, NDVI, phenological windows), weekly prices
│   ├── 04_modeling_price.ipynb       # price backtest and final (naive) model
│   └── 05_modeling_yield.ipynb       # yield modeling, tuning and evaluation
├── src/
│   ├── app.py                        # Streamlit demo
│   ├── prediccion_campo.py           # field-level (lat/lon) prediction
│   ├── features_comunes.py           # climate/NDVI features shared by notebooks and scripts
│   ├── validar_productor.py          # validation against a producer's fields (data not included)
│   ├── comparar_te.py                # final model vs. model without department history, on those fields
│   ├── data_collection.py            # NASA POWER climate download
│   ├── obtener_poligonos_departamentos.py
│   ├── descargar_ndvi_lotes.py, enviar_ndvi_lotes.py   # NDVI of individual fields (AppEEARS)
│   └── precios/                      # price data rebuild and feature experiments
├── reports/precios/                  # price experiment results
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and usage

```bash
git clone https://github.com/ML13-DEV/crops-yield-price-forecast.git
cd crops-yield-price-forecast

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Some inputs are **not versioned in git** because of their size: climate and NDVI per department (`data/raw/clima_departamentos/`, `data/raw/ndvi_departamentos/`), `data/processed/` and the trained models (`models/*.pkl`). To rebuild them:

1. Download climate with `src/data_collection.py` (NASA POWER) and NDVI through AppEEARS.
2. Run notebooks 02 and 03 (they write `data/processed/`).
3. Run notebook 04 (price ranges) and notebook 05 (yield model and the files the app reads).

Then start the app from `src/`:

```bash
cd src
streamlit run app.py
```

## Predicting a single field

Run from `src/`:

```python
from prediccion_campo import calcular_prediccion_campo, PrediccionNoDisponible

try:
    resultado = calcular_prediccion_campo(
        lat=-33.87, lon=-63.10,
        cultivo="maíz",               # girasol, maní, maíz, soja 1ra, soja 2da, trigo total
        campania="2024/2025",
        fecha_siembra="2024-10-15",
        fuente_ndvi="departamento",   # default; "punto" uses the field's own MODIS pixel (not comparable with training)
        ...  # model, features, zone maps, target-encoding table, yield history: see the docstring
    )
    print(resultado["prediccion"], resultado["ndvi"])
except PrediccionNoDisponible as e:
    print(e)
```

The script resolves the department via point-in-polygon lookup, the matching PAS/peanut zone, the target encoding and the trend features — from just latitude/longitude. It refuses to predict, with an explicit message, when:
- the crop name is not one of the valid values (it is normalized first: case and extra spaces do not matter, accents do);
- any phenological window has climate data for less than 90% of its days (the stage has not finished yet, or NASA POWER is missing days);
- the NDVI series does not cover the whole window;
- any model feature ends up missing, or the crop/zone dummies are not exactly one each.

The result includes both NDVI values (department and, if the field's pixel was downloaded, the point) and the climate coverage of each window.

## Next steps

- Incorporate combine-harvester yield-monitor data at the field level to reduce the variance compression found in validation.
- Use Matba-Rofex futures as the reference for expected harvest prices, instead of a forecasting model.
- Add historical peanut prices to the price module.
- Evaluate Sentinel-2 as a higher-resolution predictor for campaigns from 2015 onward.

## Author

**Manuel Lombardi** — Data Analyst / Data Scientist in training
[GitHub](https://github.com/ML13-DEV) · [LinkedIn](https://linkedin.com/in/manuel-lombardi-572685341)
