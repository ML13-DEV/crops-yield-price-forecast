"""Reconstruye las series diarias y semanales de precios desde los Excel crudos, ordenando por fecha
ANTES de completar los S/C. (El notebook 02 concatenaba los archivos en orden alfabético de nombre, y
en girasol, maíz y trigo ese orden no es cronológico: el forward fill rellenaba S/C con precios de
otros años.)
Uso: construir_desde_raw.py <carpeta precios_cultivos> <cotizaciones_dolar.xlsx> <salida>"""
import sys
from pathlib import Path
import pandas as pd
RAW, DOLAR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
dol = pd.read_excel(DOLAR)
dol['Fecha'] = pd.to_datetime(dol['Fecha']).dt.normalize()
dol['Divisa Compra'] = pd.to_numeric(dol['Divisa Compra'].astype(str).str.replace(r'[^0-9\-,.]', '', regex=True)
                                     .str.replace(',', '.', regex=False), errors='coerce')
dol = dol[['Fecha', 'Divisa Compra']].drop_duplicates('Fecha').sort_values('Fecha')
dol.to_csv(OUT / 'df_dolard.csv', index=False)
for carpeta in sorted(p for p in RAW.iterdir() if p.is_dir()):
    c = carpeta.name.replace('precios_', '')
    partes = []
    for f in sorted(carpeta.glob('*.xls*')):
        d = pd.read_excel(f)
        d.columns = d.columns.str.strip()
        d = d.rename(columns={'Fecha de operación': 'Fecha'})
        d['archivo'] = f.name
        partes.append(d[['Fecha', 'Precio', 'archivo']])
    d = pd.concat(partes, ignore_index=True)
    d['Fecha'] = pd.to_datetime(d['Fecha']).dt.normalize()
    d['Precio'] = pd.to_numeric(d['Precio'].replace('S/C', pd.NA), errors='coerce')
    dup = d.Fecha.duplicated(keep=False)
    if dup.any():   # si una fecha aparece en dos archivos, se queda la que tiene precio
        conflictos = d[dup].dropna(subset=['Precio']).groupby('Fecha')['Precio'].nunique()
        for fecha in conflictos[conflictos > 1].index:
            print(f'AVISO {c}: {fecha.date()} tiene dos cotizaciones distintas:',
                  d.loc[d.Fecha == fecha, ['Precio', 'archivo']].to_dict('records'))
        d = d.sort_values(['Fecha', 'Precio'], na_position='first').drop_duplicates('Fecha', keep='last')
    d = d.sort_values('Fecha')
    d['Precio'] = d['Precio'].ffill().bfill()
    d = d.merge(dol, on='Fecha', how='left')
    d['Precio en USD'] = d['Precio'] / d['Divisa Compra']
    d[['Fecha', 'Precio', 'Divisa Compra', 'Precio en USD']].to_csv(OUT / f'precios_{c}_usd.csv', index=False)
    sem = d.set_index('Fecha')['Precio en USD'].dropna().resample('W').mean().ffill()
    sem.rename('Precio en USD').reset_index().to_csv(OUT / f'Precios_{c}_semanal.csv', index=False)
    print(c, len(d), d.Fecha.min().date(), d.Fecha.max().date(), 'fechas duplicadas entre archivos:', int(dup.sum() / 2))
