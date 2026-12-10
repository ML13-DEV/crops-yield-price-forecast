"""Experimento: ¿variables adicionales mejoran a los modelos de precio frente al naive?

Diseño:
- Serie semanal en USD (Precios_{cultivo}_semanal.csv). Target: retorno a h semanas (2, 4, 8, 13).
- Predicción semanal desde 2012; reentrenamiento cada 13 semanas. Al reentrenar en t0 solo se usan filas
  cuyo target ya se conocía (i + h <= t0). Las features de cada fila usan solo información hasta esa semana.
- Selección: 2012-2019. Validación: 2020 en adelante (no se usa para elegir).
- Métrica: MAPE en t+h. Test de Diebold-Mariano (Newey-West) contra naive.
Uso: python experimento_features.py <carpeta_precios> <archivo_oni> <salida_csv> [extras_csv]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

DATA, ONI, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
EXTRAS = Path(sys.argv[4]) if len(sys.argv) > 4 else None   # tanda 2 (Chicago, blue, retenciones)
CULTIVOS = ['girasol', 'maiz', 'soja', 'trigo']
H = {'15d': 2, '30d': 4, '60d': 8, '90d': 13}
INICIO, CORTE_VALID = pd.Timestamp('2012-01-01'), pd.Timestamp('2020-01-01')
DIST_INI, DIST_FIN = pd.Timestamp('2022-09-01'), pd.Timestamp('2024-01-31')

# ---------- datos base ----------
precios = pd.DataFrame({c: pd.read_csv(DATA / f'Precios_{c}_semanal.csv', parse_dates=['Fecha'])
                         .set_index('Fecha')['Precio en USD'] for c in CULTIVOS})
fx = (pd.read_csv(DATA / 'df_dolard.csv', parse_dates=['Fecha']).set_index('Fecha')['Divisa Compra']
        .resample('W').mean().reindex(precios.index).ffill())

oni = pd.read_csv(ONI, sep=r'\s+')
mes_fin = {'DJF': 2, 'JFM': 3, 'FMA': 4, 'MAM': 5, 'AMJ': 6, 'MJJ': 7, 'JJA': 8, 'JAS': 9, 'ASO': 10,
           'SON': 11, 'OND': 12, 'NDJ': 1}
oni['fecha'] = [pd.Timestamp(year=y + (1 if s == 'NDJ' else 0), month=mes_fin[s], day=1) for s, y in zip(oni.SEAS, oni.YR)]
# se publica al mes siguiente; se usa con 2 meses de margen
oni['disponible'] = oni.fecha + pd.DateOffset(months=2)
oni_sem = oni.set_index('disponible')['ANOM'].resample('W').ffill().reindex(precios.index).ffill()


def base(y):
    d = pd.DataFrame(index=y.index)
    for k in [1, 2, 4, 8, 13]:
        d[f'lag_{k}'] = y.shift(k)
    for k in [4, 8, 13]:
        d[f'rolling_mean_{k}'] = y.rolling(k).mean()
    d['rolling_std_4'] = y.rolling(4).std()
    d['return_1'] = y.pct_change()
    return d


def propias(y):
    d = pd.DataFrame(index=y.index)
    r = y.pct_change()
    for k in [4, 13, 26, 52]:
        d[f'ret_{k}'] = y / y.shift(k) - 1
    ma52 = y.rolling(52).mean()
    d['dist_ma52'] = y / ma52 - 1
    d['z_52'] = (y - ma52) / y.rolling(52).std()
    mn, mx = y.rolling(52).min(), y.rolling(52).max()
    d['pos_rango_52'] = (y - mn) / (mx - mn)
    d['vol_13'] = r.rolling(13).std()
    d['vol_26'] = r.rolling(26).std()
    return d


def estacional(idx):
    w = idx.isocalendar().week.astype(float).values
    return pd.DataFrame({'sem_sin': np.sin(2 * np.pi * w / 52), 'sem_cos': np.cos(2 * np.pi * w / 52)}, index=idx)


def cruces(c):
    d = pd.DataFrame(index=precios.index)
    for o in CULTIVOS:
        if o != c:
            d[f'{o}_ret_4'] = precios[o] / precios[o].shift(4) - 1
            d[f'{o}_ret_13'] = precios[o] / precios[o].shift(13) - 1
    d['ratio_soja_maiz'] = precios.soja / precios.maiz
    return d


def dolar(idx):
    d = pd.DataFrame(index=idx)
    for k in [4, 13, 52]:
        d[f'fx_ret_{k}'] = fx / fx.shift(k) - 1
    d['distorsion'] = ((idx >= DIST_INI) & (idx <= DIST_FIN)).astype(float)
    return d


def clima(idx):
    return pd.DataFrame({'oni': oni_sem}, index=idx)


def extras(c, idx):
    e = pd.read_csv(EXTRAS, parse_dates=['fecha']).set_index('fecha')
    cols = [k for k in e.columns if k.startswith(c + '_') or k.startswith('comun_')]
    return e[cols].resample('W').last().reindex(idx).ffill()


def conjuntos(c):
    y = precios[c]
    b, p, s, x, f, o = base(y), propias(y), estacional(y.index), cruces(c), dolar(y.index), clima(y.index)
    sets = {
        'A_base': [b],
        'B_+propias': [b, p],
        'C_+estacional': [b, p, s],
        'D_+cruces': [b, p, s, x],
        'E_+dolar': [b, p, s, x, f],
        'F_+clima': [b, p, s, x, f, o],
    }
    if EXTRAS is not None:
        e = extras(c, y.index)
        sets['H_base+externos'] = [b, e]
        sets['G_+externos'] = [b, p, s, x, f, o, e]
    import os
    if os.environ.get('SETS'):
        sets = {k: v for k, v in sets.items() if k in os.environ['SETS'].split(',')}
    return y, {k: pd.concat(v, axis=1).replace([np.inf, -np.inf], np.nan) for k, v in sets.items()}


def modelos():
    return {
        'ridge': lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'xgb': lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                    colsample_bytree=0.8, min_child_weight=10, reg_lambda=5.0,
                                    random_state=42, verbosity=0, n_jobs=2),
        'rf': lambda: RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=20,
                                            max_features=0.5, random_state=42, n_jobs=2),
    }


def dm_p(d, h):
    media = d.mean()
    e = d - media
    n = len(e)
    g = [np.sum(e[k:] * e[:n - k]) / n for k in range(h)]
    v = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    if v <= 0:
        v = g[0]
    stat = media / np.sqrt(v / n)
    return 2 * (1 - norm.cdf(abs(stat)))


def correr(c, nombre_set, X, y, h, nombre_mod, fabrica):
    tgt = y.shift(-h) / y - 1
    df = X.assign(_y=y, _t=tgt).dropna(subset=list(X.columns) + ['_y'])
    fechas = df.index
    pos_pred = np.where(fechas >= INICIO)[0]
    filas = []
    modelo, ultimo_refit = None, -999
    for t in pos_pred:
        if t + h >= len(df) or pd.isna(df['_y'].iloc[t + h]):
            break
        if t - ultimo_refit >= 13 or modelo is None:
            tr = df.iloc[:t - h + 1].dropna(subset=['_t'])
            modelo = fabrica().fit(tr[X.columns].values, tr['_t'].values)
            ultimo_refit = t
        yt, yr = df['_y'].iloc[t], df['_y'].iloc[t + h]
        r = modelo.predict(df[X.columns].iloc[[t]].values)[0]
        filas.append((fechas[t], abs(yt - yr) / yr * 100, abs(yt * (1 + r) - yr) / yr * 100))
    return pd.DataFrame(filas, columns=['fecha', 'ape_naive', 'ape_mod'])


res = []
t0 = time.time()
for c in CULTIVOS:
    y, sets = conjuntos(c)
    for hn, h in H.items():
        for ns, X in sets.items():
            for nm, fab in modelos().items():
                if nm == 'rf' and ns not in ('A_base', 'H_base+externos', 'F_+clima'):
                    continue   # RF solo con el conjunto base y el más completo (es el más lento)
                bt = correr(c, ns, X, y, h, nm, fab)
                for periodo, m in [('seleccion', bt.fecha < CORTE_VALID), ('validacion', bt.fecha >= CORTE_VALID)]:
                    b = bt[m]
                    d = (b.ape_mod - b.ape_naive).values
                    res.append({'cultivo': c, 'horizonte': hn, 'features': ns, 'modelo': nm, 'periodo': periodo,
                                'n': len(b), 'mape_naive': b.ape_naive.mean(), 'mape_modelo': b.ape_mod.mean(),
                                'mejora_pp': b.ape_naive.mean() - b.ape_mod.mean(),
                                'pct_semanas_gana': (d < 0).mean() * 100, 'p_dm': dm_p(d, h)})
        print(f'{c} {hn} listo ({time.time() - t0:.0f}s)', flush=True)
        pd.DataFrame(res).to_csv(OUT, index=False)

pd.DataFrame(res).round(4).to_csv(OUT, index=False)
print('fin', time.time() - t0)
