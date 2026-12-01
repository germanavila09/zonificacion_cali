"""Entrena localmente la red auto-normalizada (SNN) con los parámetros que elijas y la deja lista para el visor.

Ejemplos (desde la carpeta modelo_zonificacion_cali, con el entorno activo):
    python entrenar_local.py                                  # mismos parámetros del notebook (50 × 8, 3 semillas)
    python entrenar_local.py --nombre ancha --ancho 100 --capas 4
    python entrenar_local.py --nombre rapida --epocas 10 --semillas 1
    python entrenar_local.py --nombre con_bosque --bosque      # también entrena el bosque aleatorio para comparar
    python entrenar_local.py --escenarios mis_escenarios.csv    # evalúa un CSV: nombre,M,lat,lon,prof,pisos

Salidas:
    visor/modelos-locales.js         todos los modelos entrenados (el visor los lista en «Modelo activo»)
    visor/modelos/<nombre>.json      el modelo suelto, para cargarlo en el visor publicado con «Cargar modelo»
    salidas/escenarios_<nombre>.csv  (si se pasa --escenarios) probabilidades por microzona
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import snn_nucleo as sn

BASE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser(description="Entrena la SNN de zonificación de Cali y la exporta al visor.")
ap.add_argument("--nombre", help="nombre del modelo (por defecto, según los parámetros)")
ap.add_argument("--ancho", type=int, default=50, help="neuronas por capa (50)")
ap.add_argument("--capas", type=int, default=8, help="capas ocultas (8)")
ap.add_argument("--dropout", type=float, default=0.01, help="AlphaDropout (0,01)")
ap.add_argument("--epocas", type=int, default=40, help="máximo de épocas (40)")
ap.add_argument("--lote", type=int, default=512, help="tamaño de lote (512)")
ap.add_argument("--lr", type=float, default=1e-3, help="tasa de aprendizaje de Adam (0,001)")
ap.add_argument("--paciencia", type=int, default=8, help="parada temprana (8)")
ap.add_argument("--semillas", type=int, nargs="+", default=[1, 2, 3], help="semillas del ensamble (1 2 3)")
ap.add_argument("--datos", default=str(BASE / "datos" / "escenarios_cali_entrenamiento.csv"), help="CSV de escenarios")
ap.add_argument("--estaciones", default=str(BASE / "datos" / "estaciones_cali_2026.csv"))
ap.add_argument("--bosque", action="store_true", help="entrena también el bosque aleatorio de referencia")
ap.add_argument("--escenarios", help="CSV con columnas nombre,M,lat,lon,prof,pisos para evaluar")
ap.add_argument("--visor", default=str(BASE / "visor"), help="carpeta del visor")
a = ap.parse_args()
nombre = a.nombre or f"snn_{a.ancho}x{a.capas}_d{a.dropout}_e{a.epocas}_s{len(a.semillas)}"

t0 = time.time()
print(f"Modelo «{nombre}»: {a.capas} capas × {a.ancho} neuronas, dropout {a.dropout}, hasta {a.epocas} épocas, semillas {a.semillas}")
D = sn.preparar(a.datos, a.estaciones)
print(f"Datos: {len(D['y']):,} filas · entrenamiento {len(D['tr']):,} · validación {len(D['va']):,} · prueba {len(D['te']):,}")

redes, entrenos = [], []
for s in a.semillas:
    red, info = sn.entrenar(D, s, a.ancho, a.capas, a.dropout, a.epocas, a.lote, a.lr, a.paciencia)
    redes.append(red); entrenos.append(info)

Xte, yte = D["X"][D["te"]], D["y"][D["te"]]
P_ens = np.mean([r.predict_proba(Xte) for r in redes], axis=0)
met = sn.metricas(P_ens, yte)
met_semillas = [sn.metricas(r.predict_proba(Xte), yte) for r in redes]
print("Prueba (ensamble):", ", ".join(f"{k} {v:.3f}" for k, v in met.items()))

met_bosque = None
if a.bosque:
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=1)
    rf.fit(D["X"][D["tr"]], D["y"][D["tr"]])
    met_bosque = sn.metricas(rf.predict_proba(Xte), yte)
    print("Bosque aleatorio:   ", ", ".join(f"{k} {v:.3f}" for k, v in met_bosque.items()))

e26 = sn.escenario(redes, D, 7.4, 4.99, -76.29, 103, 5)
modelo = dict(
    nombre=nombre, fecha=time.strftime("%Y-%m-%d %H:%M"), origen="entrenar_local.py",
    parametros=dict(ancho=a.ancho, capas=a.capas, dropout=a.dropout, epocas=a.epocas, lote=a.lote, lr=a.lr,
                    paciencia=a.paciencia, semillas=a.semillas, datos=Path(a.datos).name),
    metricas=met, metricas_semillas=met_semillas, metricas_bosque=met_bosque, entrenamiento=entrenos,
    variables=sn.VARIABLES, mu=[round(float(v), 6) for v in D["mu"]], sd=[round(float(v), 6) for v in D["sd"]],
    redes=[dict(W=[np.round(w, 5).tolist() for w in r.W], b=[np.round(b, 5).tolist() for b in r.b]) for r in redes],
    verificacion={z: round(float(v), 3) for z, v in e26.p_alto.items()},
    segundos=round(time.time() - t0, 1))

vis = Path(a.visor); (vis / "modelos").mkdir(parents=True, exist_ok=True)
json.dump(modelo, open(vis / "modelos" / f"{nombre}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
ruta_js = vis / "modelos-locales.js"
lista = []
if ruta_js.exists():
    txt = ruta_js.read_text(encoding="utf-8")
    try: lista = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
    except ValueError: lista = []
lista = [m for m in lista if m.get("nombre") != nombre] + [modelo]
ruta_js.write_text("// Modelos entrenados con entrenar_local.py. El visor los lista en «Modelo activo».\n"
                   "window.MODELOS_LOCALES = " + json.dumps(lista, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"Exportado a {ruta_js} ({len(lista)} modelo(s)) y {vis / 'modelos' / (nombre + '.json')}")
print("Escenario tipo 2026, P(Alto o Muy alto):", ", ".join(f"{z} {v:.0%}" for z, v in e26.p_alto.items()))

if a.escenarios:
    E = pd.read_csv(a.escenarios); filas = []
    for e in E.itertuples():
        t = sn.escenario(redes, D, e.M, e.lat, e.lon, e.prof, int(getattr(e, "pisos", 5)))
        for z, r in t.iterrows():
            filas.append(dict(escenario=getattr(e, "nombre", e.Index), zona=z, **{c: round(r[c], 4) for c in sn.CLASES}, p_alto=round(r.p_alto, 4)))
    out = BASE / "salidas" / f"escenarios_{nombre}.csv"; out.parent.mkdir(exist_ok=True)
    pd.DataFrame(filas).to_csv(out, index=False); print("Escenarios evaluados →", out)
print(f"Listo en {time.time() - t0:.0f} s. Recarga el visor (F5) y elige «{nombre}» en «Modelo activo».")
