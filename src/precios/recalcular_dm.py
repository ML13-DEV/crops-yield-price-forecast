"""Recalcula el test DM (el del experimento tenía un error) para la config elegida en 2012-2019 de cada
cultivo y horizonte, y guarda el detalle semanal."""
import sys
from pathlib import Path
import pandas as pd
# uso: recalcular_dm.py <carpeta_precios> <oni.ascii.txt> <resultados_tanda1.csv> <salida.csv>
RESULTADOS, SALIDA = sys.argv[3], sys.argv[4]
sys.argv = ['x', sys.argv[1], sys.argv[2], '/tmp/no_usar.csv']
src = (Path(__file__).parent / 'experimento_features.py').read_text().split('res = []')[0]
exec(src)
r = pd.read_csv(RESULTADOS)
s = r[r.periodo == 'seleccion']
best = s.loc[s.groupby(['cultivo', 'horizonte']).mejora_pp.idxmax()]
out, det = [], []
for _, b in best.iterrows():
    y, sets = conjuntos(b.cultivo)
    h = H[b.horizonte]
    for nm, ns in [(b.modelo, b.features), ('ridge', 'A_base')]:
        bt = correr(b.cultivo, ns, sets[ns], y, h, nm, modelos()[nm])
        bt = bt.assign(cultivo=b.cultivo, horizonte=b.horizonte, modelo=nm, features=ns)
        det.append(bt)
        for periodo, m in [('seleccion', bt.fecha < CORTE_VALID), ('validacion', bt.fecha >= CORTE_VALID)]:
            x = bt[m]; d = (x.ape_mod - x.ape_naive).values
            out.append({'cultivo': b.cultivo, 'horizonte': b.horizonte, 'config': f'{nm}/{ns}', 'periodo': periodo,
                        'mape_naive': round(x.ape_naive.mean(), 2), 'mape_modelo': round(x.ape_mod.mean(), 2),
                        'mejora_pp': round(x.ape_naive.mean() - x.ape_mod.mean(), 2), 'p_dm': round(dm_p(d, h), 3)})
o = pd.DataFrame(out).drop_duplicates()
o.to_csv(SALIDA, index=False)
print(o.pivot_table(index=['cultivo', 'horizonte', 'config'], columns='periodo', values=['mejora_pp', 'p_dm']).to_string())
