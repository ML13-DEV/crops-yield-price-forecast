"""Uso: armar_externos.py data/raw/externos data/processed <retenciones_semanal.csv> <salida.csv>
Arma externos_semanal.csv con variables de Chicago, retenciones y brecha cambiaria, por semana (cierre domingo).
Columnas con prefijo del cultivo (soja_, maiz_, trigo_, girasol_) o comun_."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
IN, PRECIOS, RET, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
A_TN = {'soja': 0.367454, 'trigo': 0.367454, 'maiz': 0.393683}   # centavos/bushel -> USD/tn
NOMBRE = {'soja': 'Soybeans', 'maiz': 'Corn', 'trigo': 'Wheat'}

def cbot(c):
    fr = [pd.read_csv(f, thousands=',') for f in glob.glob(str(IN / '**' / f'*US_{NOMBRE[c]}_Futures*.csv'), recursive=True)]
    d = pd.concat(fr)
    d['Date'] = pd.to_datetime(d['Date'], format='%m/%d/%Y')
    d = d.drop_duplicates('Date').sort_values('Date').set_index('Date')
    return (d['Price'].astype(float) * A_TN[c]).resample('W').last().ffill()

oficial = pd.read_csv(PRECIOS / 'df_dolard.csv', parse_dates=['Fecha']).set_index('Fecha')['Divisa Compra'].resample('W').mean().ffill()
blue = pd.read_csv(next(IN.rglob('*dolar*blue*.csv')), parse_dates=['fecha']).set_index('fecha')['venta_ars'].resample('W').mean()
idx = oficial.index
brecha = (blue.reindex(idx) / oficial - 1)
brecha = brecha.where(idx >= '2011-01-01').fillna(0)        # antes de 2011 no hay serie; no había cepo: brecha 0
ret = pd.read_csv(RET, parse_dates=['fecha']).set_index('fecha').reindex(idx).ffill().fillna(0) / 100

out = pd.DataFrame(index=idx)
out['comun_brecha'] = brecha
out['comun_brecha_cambio_4'] = brecha - brecha.shift(4)
out['comun_brecha_cambio_13'] = brecha - brecha.shift(13)
for c in ['soja', 'maiz', 'trigo', 'girasol']:
    local = pd.read_csv(PRECIOS / f'Precios_{c}_semanal.csv', parse_dates=['Fecha']).set_index('Fecha')['Precio en USD'].reindex(idx)
    out[f'{c}_retencion'] = ret[c]
    out[f'{c}_retencion_cambio_13'] = ret[c] - ret[c].shift(13)
    if c in A_TN:
        ch = cbot(c).reindex(idx).ffill()
        for k in [1, 4, 13]:
            out[f'{c}_cbot_ret_{k}'] = ch / ch.shift(k) - 1
        # cuánto del precio de Chicago (neto de retenciones) llega a Rosario
        captura = local / (ch * (1 - ret[c]))
        out[f'{c}_captura'] = captura
        out[f'{c}_captura_z52'] = (captura - captura.rolling(52).mean()) / captura.rolling(52).std()
        out[f'{c}_captura_cambio_4'] = captura - captura.shift(4)
out.index.name = 'fecha'
out.to_csv(OUT)
print(out.loc['2026-11'].T.round(3).to_string())
print(out.describe().T[['count', 'mean', 'min', 'max']].round(3).to_string())
