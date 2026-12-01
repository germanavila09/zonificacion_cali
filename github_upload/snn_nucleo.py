"""Núcleo reutilizable del modelo de zonificación de Cali: datos, red auto-normalizada (SNN) en NumPy y métricas.

Es el mismo código de los chunks B2–B6 de zonificacion_cali.py, empaquetado como módulo para que
entrenar_local.py pueda entrenar modelos con distintos parámetros sin correr todo el notebook.
"""
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, brier_score_loss

CLASES = ["Bajo", "Moderado", "Alto", "Muy alto"]
LAMBDA, ALPHA = 1.0507009873554805, 1.6732632423543772
VARIABLES = ["M", "prof_km", "ln_repi", "az_sin", "az_cos", "T0_min", "T0_max", "esp_terciario_m", "esp_basamento_m",
             "pisos", "Tb_s"] + [f"suelo_{s}" for s in range(6)]


def selu(z):  return LAMBDA * np.where(z > 0, z, ALPHA * (np.exp(np.minimum(z, 0)) - 1))
def dselu(z): return LAMBDA * np.where(z > 0, 1.0, ALPHA * np.exp(np.minimum(z, 0)))
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def matriz_X(df):
    """Las 17 variables de entrada, en el mismo orden que usa el visor."""
    X = pd.DataFrame({
        "M": df.M, "prof_km": df.prof_km, "ln_repi": np.log(df.repi_km),
        "az_sin": np.sin(np.radians(df.azimut)), "az_cos": np.cos(np.radians(df.azimut)),
        "T0_min": df.T0_min, "T0_max": df.T0_max, "esp_terciario_m": df.esp_terciario_m, "esp_basamento_m": df.esp_basamento_m,
        "pisos": df.pisos, "Tb_s": df.Tb_s})
    for s in range(6): X[f"suelo_{s}"] = (df.suelo == s).astype(float)
    return X[VARIABLES]


class SNN:
    """profundidad × (Lineal[ancho] → SELU → AlphaDropout[p]) → Lineal[clases] → Softmax  (SNNnet de la clase)."""
    def __init__(self, n_in, n_out, ancho=50, profundidad=8, p_drop=0.01, seed=0):
        self.r = np.random.default_rng(seed); self.p = p_drop
        tam = [n_in] + [ancho] * profundidad + [n_out]
        self.W = [self.r.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(tam[:-1], tam[1:])]   # LeCun normal
        self.b = [np.zeros(b) for b in tam[1:]]
        q = 1 - p_drop; self.a_ = -LAMBDA * ALPHA
        self.A = (q + self.a_ ** 2 * q * (1 - q)) ** -0.5; self.B = -self.A * (1 - q) * self.a_
        self.m = [np.zeros_like(w) for w in self.W + self.b]; self.v = [np.zeros_like(w) for w in self.W + self.b]; self.t = 0

    def forward(self, X, entrenando=False):
        self.cache = []; h = X
        for W, b in zip(self.W[:-1], self.b[:-1]):
            z = h @ W + b; s = selu(z); mask = None
            if entrenando and self.p > 0:
                mask = self.r.random(s.shape) >= self.p
                s = self.A * np.where(mask, s, self.a_) + self.B
            self.cache.append((h, z, mask)); h = s
        self.h_last = h
        return softmax(h @ self.W[-1] + self.b[-1])

    def backward(self, P, y, w):
        Y = np.eye(P.shape[1])[y]; g = (P - Y) * (w / w.sum())[:, None]
        gW = [None] * len(self.W); gb = [None] * len(self.b)
        gW[-1] = self.h_last.T @ g; gb[-1] = g.sum(0); dh = g @ self.W[-1].T
        for l in range(len(self.W) - 2, -1, -1):
            h_in, z, mask = self.cache[l]
            if mask is not None: dh = dh * self.A * mask
            dz = dh * dselu(z); gW[l] = h_in.T @ dz; gb[l] = dz.sum(0); dh = dz @ self.W[l].T
        return gW, gb

    def adam(self, gW, gb, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.W + self.b, gW + gb)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g; self.v[i] = b2 * self.v[i] + (1 - b2) * g ** 2
            p -= lr * (self.m[i] / (1 - b1 ** self.t)) / (np.sqrt(self.v[i] / (1 - b2 ** self.t)) + eps)

    def perdida(self, X, y, w):
        P = self.forward(X); return -(w * np.log(P[np.arange(len(y)), y] + 1e-12)).sum() / w.sum()

    def predict_proba(self, X): return self.forward(X, entrenando=False)
    def predict(self, X): return self.predict_proba(X).argmax(1)


def preparar(ruta_escenarios, ruta_estaciones, semilla=2026):
    """Lee el dataset, arma X, hace la partición por escenario (70/10/20) y estandariza con el entrenamiento."""
    esc = pd.read_csv(ruta_escenarios)
    est = pd.read_csv(ruta_estaciones)
    X_df = matriz_X(esc); y = esc.clase.map({c: i for i, c in enumerate(CLASES)}).values; grupos = esc.escenario.values
    g1 = GroupShuffleSplit(1, test_size=0.2, random_state=semilla); tr_val, te = next(g1.split(X_df, y, grupos))
    g2 = GroupShuffleSplit(1, test_size=0.125, random_state=semilla); tr_i, va_i = next(g2.split(X_df.iloc[tr_val], y[tr_val], grupos[tr_val]))
    tr, va = tr_val[tr_i], tr_val[va_i]
    mu, sd = X_df.iloc[tr].mean().values, X_df.iloc[tr].std().replace(0, 1).values
    Xs = (X_df.values - mu) / sd
    peso = len(tr) / (4 * np.bincount(y[tr], minlength=4))
    zonas = esc.groupby("zona")[["T0_min", "T0_max", "esp_terciario_m", "esp_basamento_m", "suelo"]].first()
    centro = est.groupby("zona")[["lat", "lon"]].mean()
    return dict(esc=esc, X=Xs, y=y, tr=tr, va=va, te=te, mu=mu, sd=sd, peso=peso, zonas=zonas, centro=centro, grupos=grupos)


def entrenar(D, seed, ancho=50, capas=8, dropout=0.01, epocas=40, lote=512, lr=1e-3, paciencia=8, aviso=print):
    X, y, tr, va = D["X"], D["y"], D["tr"], D["va"]
    red = SNN(X.shape[1], 4, ancho=ancho, profundidad=capas, p_drop=dropout, seed=seed); r = np.random.default_rng(seed)
    w_tr = D["peso"][y[tr]]; mejor = (-1, None, 0); hist = []
    for ep in range(1, epocas + 1):
        orden = r.permutation(len(tr))
        for k in range(0, len(orden), lote):
            idx = tr[orden[k:k + lote]]; P = red.forward(X[idx], entrenando=True)
            gW, gb = red.backward(P, y[idx], D["peso"][y[idx]]); red.adam(gW, gb, lr)
        f1v = f1_score(y[va], red.predict(X[va]), average="macro")
        hist.append(dict(epoca=ep, f1_val=round(float(f1v), 4)))
        if f1v > mejor[0]: mejor = (f1v, ([w.copy() for w in red.W], [b.copy() for b in red.b]), ep)
        elif ep - mejor[2] >= paciencia: break
    red.W, red.b = [w.copy() for w in mejor[1][0]], [b.copy() for b in mejor[1][1]]
    aviso(f"  semilla {seed}: mejor época {mejor[2]} de {len(hist)}, F1 macro validación {mejor[0]:.3f}")
    return red, dict(semilla=seed, mejor_epoca=mejor[2], epocas_corridas=len(hist), f1_val=round(float(mejor[0]), 4), historia=hist)


def metricas(P, y):
    """P: probabilidades (n × 4) en prueba."""
    p = P.argmax(1); f1c = f1_score(y, p, average=None, labels=[0, 1, 2, 3])
    alto = (y >= 2).astype(int)
    return dict(exactitud=round(float(accuracy_score(y, p)), 4), F1_macro=round(float(f1c.mean()), 4),
                F1_Bajo=round(float(f1c[0]), 4), F1_Moderado=round(float(f1c[1]), 4), F1_Alto=round(float(f1c[2]), 4),
                F1_Muy_alto=round(float(f1c[3]), 4), F1_Alto_y_Muy_alto=round(float((f1c[2] + f1c[3]) / 2), 4),
                Brier_alto=round(float(brier_score_loss(alto, P[:, 2] + P[:, 3])), 4))


def escenario(redes, D, M, lat, lon, prof, pisos=5):
    """Probabilidad de cada clase por microzona (promedio del ensamble), igual que en el notebook y el visor."""
    filas = []
    for z, r_ in D["zonas"].iterrows():
        zl, zo = D["centro"].loc[z]
        filas.append(dict(zona=z, M=M, prof_km=prof, repi_km=float(haversine(lat, lon, zl, zo)),
                          azimut=float(np.degrees(np.arctan2(lon - zo, lat - zl)) % 360), pisos=pisos, Tb_s=0.1 * pisos, **r_.to_dict()))
    d = pd.DataFrame(filas); Xz = (matriz_X(d).values - D["mu"]) / D["sd"]
    P = np.mean([m.predict_proba(Xz) for m in redes], axis=0)
    out = pd.DataFrame(P, columns=CLASES, index=d.zona); out["p_alto"] = P[:, 2] + P[:, 3]
    return out
