# Ejecuta el modelo completo (zonificacion_cali.py) y exporta lo que necesita el visor paso a paso.
# Uso: python exportar_visor.py <carpeta_con_script_y_datos> <salida.js>
import sys, json, runpy, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

base, salida = sys.argv[1], sys.argv[2]
os.chdir(base)
g = runpy.run_path(os.path.join(base, "zonificacion_cali.py"), run_name="__main__")
np_ = np

def r(x, n=4):
    if isinstance(x, (list, tuple, np.ndarray)): return [r(v, n) for v in x]
    if x is None: return None
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    if isinstance(x, (np.integer,)): return int(x)
    return x

def geom_simple(ruta, tol, nd, nombre="nombre", disolver=False):
    gj = json.load(open(ruta, encoding="utf-8"))
    feats = []
    for f in gj["features"]:
        geo = shape(f["geometry"])
        if disolver: geo = unary_union(geo.buffer(0.00005)).buffer(-0.00005)
        geo = geo.simplify(tol, preserve_topology=True)
        m = mapping(geo)
        def red(c):
            if isinstance(c[0], (float, int)): return [round(c[0], nd), round(c[1], nd)]
            return [red(x) for x in c]
        feats.append({"type": "Feature", "properties": {"nombre": f["properties"].get(nombre)},
                      "geometry": {"type": m["type"], "coordinates": red(m["coordinates"])}})
    return {"type": "FeatureCollection", "features": feats}

D = {}
DATOS = g["DATOS"]
D["comunas"] = geom_simple(DATOS / "comunas_cali.geojson", 0.0002, 5, disolver=True)
D["valle"] = geom_simple(DATOS / "municipios_valle.geojson", 0.002, 3)

# ---------- Paso 1: observado ----------
est = g["est"]
D["estaciones"] = [dict(estacion=e.estacion, zona=e.zona, suelo=e.suelo_descripcion, lat=r(e.lat, 5), lon=r(e.lon, 5),
                        pga=r(e.PGA_g, 3), sa05=r(e.Sa05_g, 3), sa10=r(e.Sa10_g, 3), sa20=r(e.Sa20_g, 3)) for e in est.itertuples()]
ZONAS, CENTRO, NOMBRE = g["ZONAS"], g["CENTRO"], g["NOMBRE"]
D["zonas"] = [dict(zona=z, nombre=NOMBRE[z], lat=r(CENTRO.loc[z, "lat"], 5), lon=r(CENTRO.loc[z, "lon"], 5),
                   T0_min=r(ZONAS.loc[z, "T0_min"]), T0_max=r(ZONAS.loc[z, "T0_max"]),
                   esp_terciario_m=r(ZONAS.loc[z, "esp_terciario_m"]), esp_basamento_m=r(ZONAS.loc[z, "esp_basamento_m"]),
                   suelo=int(ZONAS.loc[z, "suelo"])) for z in ZONAS.index]

# ---------- Paso 2: EDA ----------
esc, CLASES = g["esc"], g["CLASES"]
D["clases"] = CLASES
D["eda"] = dict(
    n_filas=len(esc), n_sismos=int(esc.escenario.nunique()),
    conteo={c: int(v) for c, v in esc.clase.value_counts().reindex(CLASES).items()},
    por_zona={z: {c: r(v, 1) for c, v in fila.items()} for z, fila in (pd.crosstab(esc.zona, esc.clase, normalize="index")[CLASES] * 100).iterrows()},
    hist_M=dict(bordes=r(np.round(np.arange(5.5, 8.0, 0.1), 1).tolist()),
                n=np.histogram(esc.drop_duplicates("escenario").M, bins=np.round(np.arange(5.5, 8.0, 0.1), 2))[0].tolist()),
    hist_prof=dict(bordes=list(range(50, 205, 10)), n=np.histogram(esc.drop_duplicates("escenario").prof_km, bins=range(50, 205, 10))[0].tolist()),
    di_zona={z: r(np.percentile(np.log10(esc.DI[esc.zona == z]), [5, 25, 50, 75, 95]).tolist(), 3) for z in esc.zona.unique()},
    rho={k: r(v, 3) for k, v in g["rho"].items()},
    particion=dict(entrena=int(len(g["tr"])), valida=int(len(g["va"])), prueba=int(len(g["te"]))),
    pesos=dict(zip(CLASES, r(g["peso_clase"].tolist(), 2))),
    rangos=dict(repi_p1=r(float(np.percentile(esc.repi_km, 1)), 1), M=r([esc.M.min(), esc.M.max()], 2), prof=r([esc.prof_km.min(), esc.prof_km.max()], 1), repi=r([esc.repi_km.min(), esc.repi_km.max()], 1)),
)

# ---------- Paso 3: entrenamiento ----------
D["entrenamiento"] = dict(
    semillas=list(g["SEMILLAS_SNN"]),
    historias=[{k: r(h[k].tolist(), 4) for k in ["epoca", "perdida_ent", "perdida_val", "f1_val"]} for h in g["historias"]],
    autonorm=dict(selu=r(g["v_s"], 4), relu=[float(f"{v:.3g}") for v in g["v_r"]], tanh=r(g["v_t"], 5),
                  media_selu=r(g["m_s"], 4)),
    gradiente=float(f"{max(g['errores_rel']):.2e}"),
    variables=list(g["X_df"].columns),
    arquitectura=dict(entradas=int(g["X_df"].shape[1]), ancho=g["SNN_ANCHO"], capas=g["SNN_PROFUNDIDAD"], salidas=4, dropout=g["SNN_DROPOUT"]),
)

# ---------- Paso 4: comparación ----------
rp = g["resumen_P2"]
met = ["exactitud", "F1_Bajo", "F1_Moderado", "F1_Alto", "F1_Muy_alto", "F1_Alto_y_Muy_alto", "F1_macro", "Brier_alto"]
D["comparacion"] = {m: {k: dict(media=r(rp.loc[m, (k, "mean")], 3), sd=r(rp.loc[m, (k, "std")], 3)) for k in met} for m in ["SNN", "Bosque aleatorio"]}
dif = np.array(g["dif"])
cnt, bordes = np.histogram(dif, bins=30)
D["bootstrap"] = dict(n=int(len(dif)), media=r(dif.mean(), 3), li=r(g["li"], 3), ls=r(g["ls_"], 3), hist=cnt.tolist(), bordes=r(bordes.tolist(), 4))
from sklearn.metrics import confusion_matrix
yte, Xte = g["yte"], g["Xte"]
D["confusion"] = {"SNN": r(confusion_matrix(yte, g["p_snn"], normalize="true").tolist(), 3),
                  "Bosque aleatorio": r(confusion_matrix(yte, g["p_rf"], normalize="true").tolist(), 3)}
cal = {}
alto = (yte >= 2).astype(int)
for nom, m in [("SNN", g["snns"][0]), ("Bosque aleatorio", g["rfs"][0])]:
    pa = m.predict_proba(Xte)[:, 2:].sum(1); k = np.digitize(pa, np.linspace(0, 1, 11)) - 1
    cal[nom] = [dict(x=r(pa[k == i].mean(), 3), y=r(alto[k == i].mean(), 3), n=int((k == i).sum())) for i in range(10) if (k == i).sum() > 30]
D["calibracion"] = cal

# ---------- Paso 5: zonificación ----------
Pz = g["Pz"]
D["Pz"] = dict(zonas=list(Pz.index), mbins=[str(c) for c in Pz.columns], valores=r(Pz.values.tolist(), 3))
e26 = g["e2026"]
D["e2026"] = [dict(zona=z, **{c: r(e26.loc[z, c], 3) for c in CLASES}, p_alto=r(e26.loc[z, "P(Alto o Muy alto)"], 3),
                   clase=e26.loc[z, "clase"], observada=g["obs_2026"][z]) for z in e26.index]
D["escenarios_sim"] = [dict(nombre=s["nombre"], M=s["M"], lat=s["lat"], lon=s["lon"], prof=s["prof_km"], pisos=s["pisos"],
                            zonas={z["zona"]: r(z["p_alto"], 3) for z in s["zonas"]}) for s in g["simulaciones"]]
D["snn"] = dict(mu=r(g["mu"].tolist(), 6), sd=r(g["sd"].tolist(), 6),
                redes=[dict(W=[r(w.tolist(), 5) for w in m.W], b=[r(b.tolist(), 5) for b in m.b]) for m in g["snns"]])
# vector de verificación: el visor debe reproducir esto
D["verificacion"] = {z: r(e26.loc[z, "P(Alto o Muy alto)"], 3) for z in e26.index}

# ---------- Paso 6: red sísmica ----------
sur = g["sur"]
D["catalogo"] = dict(lon=r(sur.longitude.values, 3), lat=r(sur.latitude.values, 3), prof=r(sur.depth.values, 0),
                     M=r(sur.mag.values, 1), anio=sur.time.dt.year.astype(int).tolist())
D["gr"] = dict(b=r(g["b_obs"], 3), a=r(g["a_obs"], 3), mc=g["mc"], n=int(g["n_b"]), grid=r(g["grid"].tolist(), 1), N=g["N_acum"].tolist())
G_real, btw, id_com, geo = g["G_real"], g["btw"], g["id_com"], g["geo"]
nodos = list(G_real.nodes); idx = {n: i for i, n in enumerate(nodos)}
D["red"] = dict(
    nodos=[dict(id=n, lat=r(geo[n][0], 3), lon=r(geo[n][1], 3), k=int(geo[n][2]), btw=r(btw[n], 5), com=int(id_com[n]), grado=int(G_real.degree(n))) for n in nodos],
    enlaces=[[idx[a], idx[b]] for a, b in G_real.edges],
    medidas={k: r(v, 4) for k, v in g["m_real"].items()},
    n_comunidades=len(g["com"]),
    modularidad=r(__import__("networkx").community.modularity(G_real, g["com"]), 3),
)
D["indice_S"] = g["tabla_S"].to_dict("records")
res, obs = g["res"], g["obs"]
D["pregunta1"] = dict(
    observado={k: r(v, 3) for k, v in obs.items()},
    replicas={m: {k: r(res[res.modelo == m][k].tolist(), 3) for k in ["S", "CV_tiempos", "rho_intermediacion", "KS_grado", "KS_tiempos", "b"]} for m in res.modelo.unique()},
    n_entrena=int(len(g["ent"])), n_prueba=int(len(g["prueba"])),
)
D["dist_consecutivos"] = dict(mediana=r(float(np.median(g["d_consec"])), 0), p90=r(float(np.percentile(g["d_consec"], 90)), 0),
                              hist=np.histogram(g["d_consec"], bins=range(0, 2100, 100))[0].tolist(), bordes=list(range(0, 2100, 100)))

# ---------- Paso 7: caminata -> SNN ----------
tabla_G = g["tabla_G"]
D["G_tabla"] = {z: dict(caminata=r(tabla_G.loc[z, "Caminata aleatoria"], 1), poisson=r(tabla_G.loc[z, "Poisson independiente"], 1)) for z in tabla_G.index}
D["G_n"] = {n: int(len(ev)) for n, (d, ev) in g["res_G"].items()}
# Secuencias de demostración, evento por evento, con la evaluación de la SNN
PROF_REP, esc_rng = g["PROF_REP"], (esc.M.min(), esc.M.max(), esc.repi_km.min(), esc.repi_km.max())
snns, mu, sd, matriz_X, haversine = g["snns"], g["mu"], g["sd"], g["matriz_X"], g["haversine"]
def secuencia(gen, n, seed):
    rr = np.random.default_rng(seed); seq, dts, ms = gen(n, rr)
    pasos = []
    for i, (c, m) in enumerate(zip(seq, ms)):
        la, lo, k = g["celda_a_geo"](c)
        paso = dict(c=idx.get(c, -1), lat=r(la, 3), lon=r(lo, 3), k=int(k), M=r(float(m), 1), dt=r(float(dts[i - 1]), 2) if i > 0 else 0)
        en_rango = k in PROF_REP and esc_rng[0] <= m <= esc_rng[1]
        if en_rango:
            filas = []
            for z, r_ in ZONAS.iterrows():
                zl, zo = CENTRO.loc[z]
                filas.append(dict(zona=z, M=float(m), prof_km=PROF_REP[k], repi_km=float(haversine(la, lo, zl, zo)),
                                  azimut=float(np.degrees(np.arctan2(lo - zo, la - zl)) % 360), pisos=5, Tb_s=0.5, **r_.to_dict()))
            d = pd.DataFrame(filas)
            if d.repi_km.between(esc_rng[2], esc_rng[3]).all():
                Xz = (matriz_X(d).values - mu) / sd
                P = np.mean([s.predict_proba(Xz)[:, 2:].sum(1) for s in snns], axis=0)
                paso["p"] = r(P.tolist(), 3)
        pasos.append(paso)
    return pasos
D["demo"] = dict(zonas=list(ZONAS.index), caminata=secuencia(g["gen_caminata"], 3000, 101), poisson=secuencia(g["gen_poisson"], 3000, 101))

with open(salida, "w", encoding="utf-8") as f:
    f.write("// Datos del visor paso a paso · generado por exportar_visor.py a partir de zonificacion_cali.py\n")
    f.write("window.SIM = " + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n")
print("listo", os.path.getsize(salida) / 1e6, "MB")
print("eventos evaluados demo:", sum("p" in p for p in D["demo"]["caminata"]), sum("p" in p for p in D["demo"]["poisson"]))
