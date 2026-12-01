# Agrega a simulacion-data.js lo necesario para generar la caminata y Poisson en el navegador
# (mismo método que el chunk A6 de zonificacion_cali.py: ajuste con 1977–2008, celdas de 0,25° y 3 rangos de profundidad).
# Uso: python agregar_generador.py simulacion-data.js ../datos/catalogo-usgs-20210119.csv
import sys, json, math
import numpy as np, pandas as pd

datos, ruta_cat = sys.argv[1:3]
txt = open(datos, encoding="utf-8").read()
S = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])

TAM, LAT0, LON0, MC, CORTE = 0.25, -5.99, -85.0, 4.3, "2009-01-01"
cat = pd.read_csv(ruta_cat, parse_dates=["time"]).dropna(subset=["time", "latitude", "longitude", "depth", "mag"]).sort_values("time")
sur = cat[(cat.latitude < 6.2) & (cat.time >= "1977-01-01") & (cat.mag >= 4.0)].reset_index(drop=True)
def celda(la, lo, p):
    return f"{int(np.floor((la - LAT0) / TAM))}_{int(np.floor((lo - LON0) / TAM))}_{1 if p <= 30 else (2 if p <= 100 else 3)}"
sur["celda"] = [celda(a, o, p) for a, o, p in zip(sur.latitude, sur.longitude, sur.depth)]
ent = sur[sur.time < pd.Timestamp(CORTE, tz="UTC")].reset_index(drop=True)
seq = ent.celda.tolist()
celdas, frec = np.unique(seq, return_counts=True)
idx = {c: i for i, c in enumerate(celdas)}
trans = [dict() for _ in celdas]
for a, b in zip(seq[:-1], seq[1:]):
    t = trans[idx[a]]; t[idx[b]] = t.get(idx[b], 0) + 1
mags = ent.groupby("celda").mag.apply(lambda s: [round(float(v), 1) for v in s]).to_dict()
m = ent.mag.round(1).values; m_c = m[m >= MC - 1e-9]
b = math.log10(math.e) / (m_c.mean() - (MC - 0.05))
bajo = ent.mag[ent.mag < MC].round(1).tolist()

def geo(c):
    i, j, k = map(int, c.split("_")); return [round(LAT0 + (i + 0.5) * TAM, 3), round(LON0 + (j + 0.5) * TAM, 3), k]

S["generador"] = dict(
    metodo="Ajustado con el catálogo USGS 1977–2008 (lat < 6,2°, M ≥ 4), celdas de 0,25° y 3 rangos de profundidad, como el chunk A6.",
    celdas=[geo(c) for c in celdas], pi=[round(float(f) / len(seq), 6) for f in frec],
    trans=[[[int(k), int(v)] for k, v in t.items()] for t in trans],
    mags=[mags[c] for c in celdas],
    poisson=dict(mc=MC, b=round(b, 4), frac_bajo=round(float((ent.mag < MC).mean()), 4), mags_bajo=bajo))
with open(datos, "w", encoding="utf-8") as fh:
    fh.write("// Datos del visor · generado por exportar_visor.py + agregar_capas.py + agregar_generador.py\n")
    fh.write("window.SIM = " + json.dumps(S, ensure_ascii=False, separators=(",", ":")) + ";\n")
print(f"celdas {len(celdas)}, transiciones {sum(len(t) for t in trans)}, b {b:.3f}, sismos de ajuste {len(ent)}")
