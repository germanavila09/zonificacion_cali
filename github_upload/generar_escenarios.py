"""
Generador de escenarios sísmicos aleatorios para Santiago de Cali y conjunto de entrenamiento
para la Self-Normalizing Net (Wolfram Neural Net Repository).

PROTOTIPO. Todo lo marcado como PROVISIONAL se reemplaza cuando lleguen los insumos de la sección 9
de la propuesta (catálogo, microzonificación 2005, espectros MZS-Cali, historia de la RAC).

Cadena de cálculo por escenario s y microzona z:
  1. Fuente aleatoria: hipocentro intraplaca muestreado alrededor de los sismos históricos de la Tabla 2 del
     Informe #1 (Univalle-OSSO) y magnitud de una Gutenberg-Richter truncada.
  2. Trayectoria: movimiento en roca con un árbol lógico 50/50 de dos GMPE para intraplaca (OpenQuake):
     Abrahamson et al. (2016) BC Hydro [AbrahamsonEtAl2015SSlab] y Zhao et al. (2006) [ZhaoEtAl2006SSlab].
     Variabilidad: término entre eventos (tau) común a la ciudad y término intraevento (phi) por microzona.
  3. Sitio: amplificación aparente por microzona, ln AF_z(T) = ln(Sa observado / Sa roca predicho) en el sismo
     del 10-ago-2026, interpolada en ln T, con incertidumbre lognormal (PROVISIONAL: un solo evento).
  4. Etiqueta: índice de demanda DI = Sa_sitio(T_b) / Sa_ref(T_b), con T_b = 0,1 N (NSR-10 A.4.2) y Sa_ref
     el espectro NSR-10 para Aa = Av = 0,25 y suelo tipo B (PROVISIONAL hasta tener los espectros MZS-Cali).
     Clases: Bajo < 0,25 ≤ Moderado < 0,5 ≤ Alto < 1 ≤ Muy alto.

Uso:
    python escenarios_cali.py --salida <carpeta> [--n 10000] [--b 0.92] [--semilla 2026]
Requiere: openquake.engine (hazardlib), numpy, pandas, scikit-learn, matplotlib.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openquake.hazardlib.gsim.abrahamson_2015 import AbrahamsonEtAl2015SSlab
from openquake.hazardlib.gsim.zhao_2006 import ZhaoEtAl2006SSlab
from openquake.hazardlib.contexts import simple_cmaker

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})

EPI_2026 = dict(lat=4.99, lon=-76.29, prof=103.0, M=7.4)
# Estaciones (Informe #1, tablas 4, 6 y 7). Sa observado = envolvente EW/NS.
EST = pd.DataFrame([
    ("RAC03", 3.408836, -76.552635, "Zona 3",  0.29, 0.63, 0.71, 0.43),
    ("NOVA",  3.374694, -76.520998, "Zona 4D", 0.10, 0.17, 0.35, 0.090),
    ("IMBA",  3.426428, -76.544975, "Zona 4C", 0.19, 0.34, 0.42, 0.090),
    ("SOLEV", 3.446993, -76.557669, "Zona 1",  0.04, 0.06, 0.05, 0.03),
    ("JARC",  3.366739, -76.526876, "Zona 4D", 0.10, 0.26, 0.16, 0.070),
    ("CLOCC", 3.460490, -76.530362, "Zona 4A", 0.12, 0.25, 0.16, 0.04),
    ("COALA", 3.446248, -76.480659, "Zona 6",  0.17, 0.52, 0.23, 0.16),
], columns=["est", "lat", "lon", "zona", "PGA", "SA05", "SA10", "SA20"])
EST["SAMAX"] = [0.84, 0.36, 0.73, 0.14, 0.46, 0.36, 0.82]   # Tabla 7: Sa máx (g)
EST["TMAX"] = [0.44, 1.14, 0.68, 0.32, 0.82, 0.26, 0.33]    # Tabla 7: periodo asociado (s)
CTRUJ = dict(lat=4.22, lon=-76.32, pga_geo=math.sqrt(0.096 * 0.133))  # ubicación aproximada; solo control de la GMPE

# Microzonas con estación (Informe #1, sección 3.1). Zonas 2, 4B, 4E y 5: pendientes.
ZONAS = {
    "Zona 1":  dict(nombre="Cerros (roca)",              T0=(0.20, 0.30), terciario=0,    basamento=0,    suelo=0),
    "Zona 3":  dict(nombre="Piedemonte",                 T0=(0.60, 1.20), terciario=300,  basamento=1000, suelo=1),
    "Zona 4A": dict(nombre="Abanico medio de Cali",      T0=(1.00, 1.30), terciario=400,  basamento=1200, suelo=2),
    "Zona 4C": dict(nombre="Abanico de Cañaveralejo",    T0=(1.50, 2.00), terciario=600,  basamento=1200, suelo=3),
    "Zona 4D": dict(nombre="Abanico de Meléndez y Lili", T0=(0.50, 1.30), terciario=150,  basamento=600,  suelo=4),
    "Zona 6":  dict(nombre="Llanura aluvial",            T0=(1.40, 1.75), terciario=1100, basamento=1900, suelo=5),
}
# Sismicidad intraplaca histórica (Informe #1, Tabla 2): lat, lon, M, profundidad
HIST = np.array([
    [7.2, -75.3, 6.4, 120], [3.96, -76.31, 6.1, 120], [4.68, -75.69, 7.0, 150], [4.49, -75.51, 6.8, 163],
    [5.17, -76.35, 6.5, 64], [4.58, -75.57, 6.2, 150], [4.73, -76.16, 7.2, 110], [4.06, -76.56, 6.4, 71],
    [1.113, -77.561, 7.0, 163], [4.99, -76.29, 7.4, 103]])
IMTS = ["PGA", "SA(0.2)", "SA(0.3)", "SA(0.4)", "SA(0.5)", "SA(0.6)", "SA(0.7)", "SA(0.8)", "SA(0.9)", "SA(1.0)", "SA(2.0)"]
PER = np.array([0.01, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0])
CLASES = ["Bajo", "Moderado", "Alto", "Muy alto"]


def dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def gmpe(M, prof, repi):
    """Media ln Sa en roca (árbol lógico 50/50), tau y phi promedio. Vectorizado."""
    n = len(M)
    cm = simple_cmaker([AbrahamsonEtAl2015SSlab(), ZhaoEtAl2006SSlab()], IMTS)
    ctx = cm.new_ctx(n)
    rh = np.sqrt(repi ** 2 + prof ** 2)
    ctx.mag = M; ctx.hypo_depth = prof; ctx.rhypo = rh; ctx.rrup = rh
    ctx.vs30 = 760.0; ctx.backarc = False; ctx.sids = np.arange(n)
    mean, sig, tau, phi = cm.get_mean_stds([ctx])
    return mean.mean(0).T, tau.mean(0).T, phi.mean(0).T  # (n, nIMT)


def sa_ref(T, Aa=0.25, Av=0.25, Fa=1.0, Fv=1.0):
    """Espectro NSR-10 (I = 1). PROVISIONAL: suelo tipo B como referencia común."""
    T = np.asarray(T, float)
    Tc, TL = 0.48 * Av * Fv / (Aa * Fa), 2.4 * Fv
    return np.where(T <= Tc, 2.5 * Aa * Fa, np.where(T <= TL, 1.2 * Av * Fv / T, 1.2 * Av * Fv * TL / T ** 2))


def clase(di):
    return np.select([di < 0.25, di < 0.5, di < 1.0], CLASES[:3], CLASES[3])


def residuales_2026():
    """Amplificación aparente ln(obs/pred_roca) por estación y periodo en el sismo de 2026."""
    repi = dist_km(EPI_2026["lat"], EPI_2026["lon"], EST.lat.values, EST.lon.values)
    mu, tau, phi = gmpe(np.full(len(EST), EPI_2026["M"]), np.full(len(EST), EPI_2026["prof"]), repi)
    cols = {"PGA": 0, "SA05": 4, "SA10": 9, "SA20": 10}
    R = pd.DataFrame({c: np.log(EST[c].values) - mu[:, j] for c, j in cols.items()})
    R.insert(0, "zona", EST.zona.values); R.insert(0, "est", EST.est.values); R["repi_km"] = repi.round(1)
    pred = pd.DataFrame({c: np.exp(mu[:, j]) for c, j in cols.items()}); pred.insert(0, "est", EST.est.values)
    rc = dist_km(EPI_2026["lat"], EPI_2026["lon"], CTRUJ["lat"], CTRUJ["lon"])
    mct, _, _ = gmpe(np.array([7.4]), np.array([103.0]), np.array([rc]))
    ctruj = dict(repi_km=round(float(rc), 1), pga_pred=round(float(np.exp(mct[0, 0])), 3), pga_obs=round(CTRUJ["pga_geo"], 3),
                 resid_ln=round(float(np.log(CTRUJ["pga_geo"]) - mct[0, 0]), 2), tau=round(float(tau[0, 0]), 2), phi=round(float(phi[0, 0]), 2))
    return R, pred, ctruj, mu


def espectro_obs(e):
    """Cinco puntos del espectro registrado: PGA, 0,5, 1 y 2 s, y el máximo espectral en su periodo."""
    T = np.array([0.01, 0.5, 1.0, 2.0, e.TMAX]); S = np.array([e.PGA, e.SA05, e.SA10, e.SA20, e.SAMAX], float)
    o = np.argsort(T)
    return T[o], S[o]


def af_zona(R, mu_est):
    """ln AF por zona en la grilla PER: residuo ln(obs/roca) de cada estación con sus 5 puntos espectrales,
    interpolado en ln T y promediado entre las estaciones de la zona."""
    curvas = {}
    for i, e in EST.iterrows():
        T, S = espectro_obs(e)
        res = np.log(S) - np.interp(np.log(T), np.log(PER), mu_est[i])
        curvas.setdefault(e.zona, []).append(np.interp(np.log(PER), np.log(T), res))
    return {z: np.mean(v, 0) for z, v in curvas.items()}


def generar(n, b, seed, lnAF, sigma_sitio=0.35, mmin=5.5, mmax=7.9):
    rng = np.random.default_rng(seed)
    cali = (3.4516, -76.5320)
    # Fuente: anclas históricas a < 350 km de Cali, con dispersión
    d_anc = dist_km(cali[0], cali[1], HIST[:, 0], HIST[:, 1])
    anc = HIST[d_anc < 350]
    k = rng.integers(0, len(anc), n)
    lat = anc[k, 0] + rng.normal(0, 0.35, n)
    lon = anc[k, 1] + rng.normal(0, 0.35, n)
    prof = np.clip(anc[k, 3] + rng.normal(0, 20, n), 50, 200)
    beta = b * math.log(10)
    M = mmin - np.log(1 - rng.random(n) * (1 - math.exp(-beta * (mmax - mmin)))) / beta  # G-R truncada
    zonas = list(lnAF)
    zc = EST.groupby("zona")[["lat", "lon"]].mean()
    filas = []
    eta_tau = rng.standard_normal(n)  # término entre eventos, común a la ciudad
    for z in zonas:
        repi = dist_km(lat, lon, zc.loc[z, "lat"], zc.loc[z, "lon"])
        mu, tau, phi = gmpe(M, prof, repi)
        eps = rng.standard_normal(n)
        ln_roca = mu + eta_tau[:, None] * tau + eps[:, None] * phi
        ln_sitio = ln_roca + lnAF[z][None, :] + rng.normal(0, sigma_sitio, n)[:, None]
        N = rng.integers(2, 11, n)  # pisos
        Tb = 0.1 * N
        ln_sa_tb = np.array([np.interp(np.log(t), np.log(PER), row) for t, row in zip(Tb, ln_sitio)])
        di = np.exp(ln_sa_tb) / sa_ref(Tb)
        info = ZONAS[z]
        az = np.degrees(np.arctan2(lon - zc.loc[z, "lon"], lat - zc.loc[z, "lat"])) % 360
        filas.append(pd.DataFrame(dict(
            escenario=np.arange(n), zona=z, M=M.round(2), prof_km=prof.round(1), repi_km=repi.round(1), azimut=az.round(1),
            T0_min=info["T0"][0], T0_max=info["T0"][1], T0_rep=round(sum(info["T0"]) / 2, 3),
            esp_terciario_m=info["terciario"], esp_basamento_m=info["basamento"], suelo=info["suelo"],
            pisos=N, Tb_s=Tb.round(2),
            lnPGA=ln_sitio[:, 0].round(4), lnSA05=ln_sitio[:, 4].round(4), lnSA10=ln_sitio[:, 9].round(4), lnSA20=ln_sitio[:, 10].round(4),
            DI=di.round(4), clase=clase(di))))
    return pd.concat(filas, ignore_index=True)


def fig_amplificacion(R, ctruj, out):
    M = R.set_index("est")[["PGA", "SA05", "SA10", "SA20"]]
    M = M.loc[R.sort_values("PGA", ascending=False).est]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    im = ax.imshow(np.exp(M.values), cmap="YlOrRd", norm=matplotlib.colors.LogNorm(0.3, 30), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = math.exp(M.values[i, j])
            ax.text(j, i, f"×{v:.1f}", ha="center", va="center", fontsize=9, color="white" if v > 8 else "black")
    zon = R.set_index("est").zona
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([f"{e} ({zon[e]})" for e in M.index])
    ax.set_xticks(range(4)); ax.set_xticklabels(["PGA", "Sa(0,5 s)", "Sa(1,0 s)", "Sa(2,0 s)"])
    cb = fig.colorbar(im, ax=ax); cb.set_label("Registrado / predicho en roca")
    ax.set_title("Amplificación aparente del sismo del 10-ago-2026 en Cali\n(observado / mediana GMPE intraplaca en roca, Vs30 = 760 m/s)")
    fig.text(0.01, 0.01, f"GMPE: 50 % BC Hydro 2016 + 50 % Zhao 2006 (OpenQuake). Control en roca CTRUJ: PGA obs {ctruj['pga_obs']} g frente a "
             f"pred {ctruj['pga_pred']} g (residuo ln = {ctruj['resid_ln']}).", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, dpi=180); plt.close(fig)


def fig_zonificacion(df, out):
    df = df.copy()
    df["Mbin"] = pd.cut(df.M, [5.5, 6.0, 6.5, 7.0, 7.5, 8.0], labels=["5,5–6,0", "6,0–6,5", "6,5–7,0", "7,0–7,5", "7,5–7,9"])
    df["alto"] = df.clase.isin(["Alto", "Muy alto"])
    sub = df[(df.pisos >= 4) & (df.pisos <= 7)]
    P = sub.groupby(["zona", "Mbin"], observed=True).alto.mean().unstack()
    orden = P.mean(1).sort_values(ascending=False).index
    P = P.loc[orden]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    im = axs[0].imshow(P.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            axs[0].text(j, i, f"{100 * v:.0f} %", ha="center", va="center", fontsize=9, color="white" if v > 0.55 else "black")
    axs[0].set_yticks(range(len(P))); axs[0].set_yticklabels([f"{z} · {ZONAS[z]['nombre']}" for z in P.index], fontsize=8.5)
    axs[0].set_xticks(range(P.shape[1])); axs[0].set_xticklabels(P.columns); axs[0].set_xlabel("Magnitud del escenario intraplaca")
    axs[0].set_title("P(riesgo Alto o Muy alto) · edificios de 4 a 7 pisos")
    fig.colorbar(im, ax=axs[0], fraction=0.035)
    cnt = df.groupby(["zona", "clase"]).size().unstack(fill_value=0)[CLASES]
    cnt = (cnt.T / cnt.sum(1)).T.loc[orden]
    left = np.zeros(len(cnt))
    for c, col in zip(CLASES, ["#27ae60", "#f1c40f", "#e67e22", "#c0392b"]):
        axs[1].barh(range(len(cnt)), cnt[c], left=left, color=col, label=c); left += cnt[c].values
    axs[1].set_yticks(range(len(cnt))); axs[1].set_yticklabels(cnt.index); axs[1].invert_yaxis()
    axs[1].set_xlabel("Proporción de escenarios (todas las alturas)"); axs[1].legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    axs[1].set_title("Clases de riesgo por microzona")
    fig.text(0.01, 0.01, "PROTOTIPO con escenarios sintéticos: amplificación calibrada con un solo evento y espectro de referencia NSR-10 tipo B provisional.", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, dpi=180); plt.close(fig)


def baseline_rf(df, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import accuracy_score, f1_score
    X = df[["M", "prof_km", "repi_km", "azimut", "T0_min", "T0_max", "esp_terciario_m", "esp_basamento_m", "suelo", "pisos", "Tb_s"]]
    y = df.clase
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, df.escenario))
    rf = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(X.iloc[tr], y.iloc[tr])
    p = rf.predict(X.iloc[te])
    # techo: el ruido aleatorio (tau, phi, sitio) no es observable desde las variables de entrada
    return dict(exactitud=round(accuracy_score(y.iloc[te], p), 3), f1_macro=round(f1_score(y.iloc[te], p, average="macro"), 3),
                importancia={k: round(v, 3) for k, v in sorted(zip(X.columns, rf.feature_importances_), key=lambda t: -t[1])[:6]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True, type=Path)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--b", type=float, default=0.92, help="b de Gutenberg-Richter (PROVISIONAL: León et al. 2018, M>=4)")
    ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args()
    (a.salida / "figuras").mkdir(parents=True, exist_ok=True); (a.salida / "datos").mkdir(parents=True, exist_ok=True)
    R, pred, ctruj, mu_est = residuales_2026()
    lnAF = af_zona(R, mu_est)
    fig_amplificacion(R, ctruj, a.salida / "figuras" / "fig9_cali_amplificacion_2026.png")
    df = generar(a.n, a.b, a.semilla, lnAF)
    df.to_csv(a.salida / "datos" / "escenarios_cali_entrenamiento.csv", index=False)
    fig_zonificacion(df, a.salida / "figuras" / "fig10_cali_zonificacion_probabilistica.png")
    # Repetición del sismo de 2026 con las medianas (CIRCULAR: la amplificación sale de este mismo evento)
    obs_di = {}
    for _, e in EST.iterrows():
        Tb = np.array([0.4, 0.5, 0.6, 0.7])
        T, S = espectro_obs(e)
        sa = np.exp(np.interp(np.log(Tb), np.log(T), np.log(S)))
        obs_di[e.est] = dict(zona=e.zona, DI_4a7_pisos=round(float(np.mean(sa / sa_ref(Tb))), 2), clase=str(clase(np.mean(sa / sa_ref(Tb)))))
    res = dict(
        gmpe_2026=dict(ctruj=ctruj, prediccion_roca_estaciones=pred.round(3).to_dict("records"),
                       amplificacion_aparente=R.assign(**{c: np.exp(R[c]).round(2) for c in ["PGA", "SA05", "SA10", "SA20"]}).to_dict("records")),
        dataset=dict(filas=len(df), escenarios=a.n, zonas=sorted(df.zona.unique()), b=a.b,
                     clases=df.clase.value_counts().to_dict()),
        di_observado_2026=obs_di,
        baseline_random_forest=baseline_rf(df, a.semilla))
    json.dump(res, open(a.salida / "datos" / "resultados_cali.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
