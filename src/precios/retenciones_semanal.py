"""Arma la alícuota de retenciones vigente por semana y por grano, a partir de retenciones_cambios.csv.
Entre sep-2018 y dic-2019 (Decreto 793/2018) suma la parte de 4 ARS por USD (con tope de 12%) usando la divisa BNA."""
import sys
import pandas as pd
CAMBIOS, DOLAR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
c = pd.read_csv(CAMBIOS, parse_dates=['fecha_desde']).sort_values('fecha_desde')
fx = pd.read_csv(DOLAR, parse_dates=['Fecha']).set_index('Fecha')['Divisa Compra'].resample('D').last().ffill()
dias = pd.date_range('2002-01-01', fx.index.max(), freq='D')
d = c.set_index('fecha_desde').reindex(dias, method='ffill')
extra = (400 / fx.reindex(dias).ffill()).clip(upper=12)
m = d.esquema == 'pesos_por_dolar'
for g in ['soja', 'maiz', 'trigo', 'girasol']:
    d.loc[m, g] = d.loc[m, g] + extra[m]
sem = d[['soja', 'maiz', 'trigo', 'girasol']].astype(float).resample('W').mean().round(2)
sem.index.name = 'fecha'
sem.to_csv(OUT)
print(sem.loc['2018-08':'2020-01'].iloc[::8]); print(sem.tail(3))
