# =================================================================================================
#  Zonificación probabilística del riesgo sísmico de Santiago de Cali
#  Redes complejas de sismicidad + red neuronal auto-normalizada (SNN)
#  Fundamentos de Computación Inteligente · Doctorado en Ingeniería · Universidad del Valle
#  Germán Ávila Rodríguez · Laboratorio TerrarIA
#
#  CÓMO USARLO EN VS CODE
#   0. Si el kernel no tiene las librerías, la primera celda (0 · Dependencias) las instala sola.
#   1. Crear el entorno conda:  conda env create -f environment.yml   y   conda activate zonificacion-cali
#      (alternativa sin conda: python -m venv .venv  y  pip install -r requirements.txt).
#      En VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → zonificacion-cali.
#      También está la versión notebook: zonificacion_cali.ipynb (kernel → zonificacion-cali).
#   2. Instalar la extensión "Jupyter" de Microsoft. Cada bloque que empieza con "# %%" es una celda:
#      "Run Cell" (Shift+Enter) la ejecuta en la ventana interactiva y deja las variables en memoria.
#   3. Ajustar los parámetros del chunk P y volver a correr solo los chunks que dependan del cambio.
#   4. También corre de punta a punta:  python zonificacion_cali.py   (guarda todo en salidas/).
#
#  ESTRUCTURA DE CHUNKS
#   P  Parámetros (lo que se ajusta)          A  Red sísmica de mundo pequeño (pregunta 1)
#   B  EDA del dataset, SNN vs bosque aleatorio (pregunta 2)   C  Contraste con la red de acelerógrafos del SGC
#   G  Caminata aleatoria → SNN entrenada     D  Simulador de escenarios
#   E  Exportación para el visor del Laboratorio TerrarIA
#  ORDEN: primero se entrenan los modelos (B), luego la red sísmica (A) y al final la caminata evalúa con la SNN (G).
#  MODO_RAPIDO = True en el chunk P: recorrido completo en ≈ 1 minuto.
#
#  Alcance: escenarios simulados; amplificación calibrada con un solo sismo (10-ago-2026);
#  espectro de referencia provisional (NSR-10, suelo tipo B). No sustituye la microzonificación oficial.
# =================================================================================================


# %% [markdown]
# > 📘 **0 · Dependencias.** Revisa si el Python del kernel tiene numpy, pandas, matplotlib, networkx, scipy, scikit-learn e IPython, e instala lo que falte con `pip`, usando el mismo Python del kernel (`sys.executable`).
# >
# > 🔎 **Qué mirar:** La lista de versiones y la ruta del Python. Si instaló algo, pulsa **Restart** y vuelve a correr.

# %% 0 · Dependencias (instala lo que falte en el kernel activo)
# Corre esta celda primero. Si el kernel ya tiene todo, solo imprime las versiones.
# Instala en el MISMO Python del kernel (sys.executable), sin importar si es conda, venv o el global.
import sys, subprocess, importlib, importlib.util

_REQUERIDOS = {            # módulo : paquete en pip
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib", "networkx": "networkx",
    "scipy": "scipy", "sklearn": "scikit-learn", "IPython": "ipython",
}
_faltan = [pip for mod, pip in _REQUERIDOS.items() if importlib.util.find_spec(mod) is None]
if _faltan:
    print("Instalando en", sys.executable, "->", _faltan)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_faltan])
    importlib.invalidate_caches()
    print("Listo. Si algún import falla en la celda siguiente, reinicia el kernel (Restart) y vuelve a correr.")
for _m in _REQUERIDOS:
    try:
        print(f"{_m:<11}", importlib.import_module(_m).__version__)
    except Exception as e:
        print(f"{_m:<11}", "sin __version__" if isinstance(e, AttributeError) else f"ERROR: {e}")
print("Python     ", sys.version.split()[0], "·", sys.executable)


# %% [markdown]
# > 📘 **P · Parámetros.** Es el panel de control: importa las librerías, busca la carpeta de datos, crea `salidas/` y define todo lo ajustable (semillas, arquitectura de la SNN, `MODO_RAPIDO`, escenarios). También define funciones de apoyo: `mostrar`, `ver`, `haversine` (distancia en km sobre la Tierra) y `dibujar_geojson` (mapas sin geopandas).
# >
# > 🔎 **Qué mirar:** Las líneas `Datos:`, `Salidas:` y `Modo interactivo: True`.

# %% P · Parámetros (ajustar aquí)
from pathlib import Path
import sys, json, math, time, textwrap, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, brier_score_loss

warnings.filterwarnings("ignore")
INTERACTIVO = "ipykernel" in sys.modules           # True en la ventana interactiva de VS Code / Jupyter
if not INTERACTIVO:
    matplotlib.use("Agg")

# ---- Rutas ----------------------------------------------------------------------------------
# El modelo busca la carpeta con los datos (catalogo-usgs-20210119.csv y compañía) en este orden.
# Si no la encuentra, escribe aquí la ruta a mano:  RUTA_DATOS = Path(r"G:\Mi unidad\...\Datos_Sismo")
RUTA_DATOS = None
RUTA_SALIDAS = None            # por defecto: carpeta "salidas" junto al notebook / script

try:
    BASE = Path(__file__).resolve().parent
except NameError:                                   # notebook / ventana interactiva: usar la carpeta de trabajo
    BASE = Path.cwd()

_CANDIDATAS = [RUTA_DATOS] if RUTA_DATOS else []
_CANDIDATAS += [BASE / "datos", BASE / "Datos_Sismo", BASE.parent / "Datos_Sismo", BASE.parent / "datos",
                BASE / "modelo_zonificacion_cali" / "datos",
                Path(r"G:\Mi unidad\01_UNIVALLE\Doctorado\Semestre_1\FUNDAMENTOS DE COMPUTACIÓN INTELIGENTE-01\Datos_Sismo"),
                Path(r"E:\laboratorio_TerrarIA\observatorios\georiesgo\modelo_zonificacion_cali\datos")]
DATOS = next((Path(c) for c in _CANDIDATAS if (Path(c) / "catalogo-usgs-20210119.csv").exists()), None)
assert DATOS is not None, ("No encuentro los datos. Asigna RUTA_DATOS a la carpeta que contiene "
                           "catalogo-usgs-20210119.csv. Busqué en:\n  " + "\n  ".join(map(str, _CANDIDATAS)))
SALIDAS = Path(RUTA_SALIDAS) if RUTA_SALIDAS else BASE / "salidas"
SALIDAS.mkdir(exist_ok=True)

# ---- Parámetros generales ----
SEMILLA = 2026
EJECUTAR_PARTE_A = True        # red sísmica y pregunta 1 (≈ 1,5 min)
NSIM_NULOS = 30                # redes aleatorias por tamaño de celda (el artículo usa 80)
REPS_P1 = 20                   # catálogos sintéticos por generador en la pregunta 1
TAMANOS_CELDA = [0.25, 0.5, 1.0]   # grados (≈ 28, 56 y 111 km)
CORTE_P1 = "2009-01-01"        # ajusta con 1977–2008 y evalúa con 2009–2021

# ---- Parámetros de la SNN (equivalente a SNNnet[0.01, 50, 8] de la clase) ----
SNN_ANCHO, SNN_PROFUNDIDAD, SNN_DROPOUT = 50, 8, 0.01
SNN_EPOCAS, SNN_LOTE, SNN_LR, SNN_PACIENCIA = 40, 512, 1e-3, 8
SEMILLAS_SNN = (1, 2, 3)
SEMILLAS_RF = (1, 2, 3)         # bosques aleatorios de la línea base

# ---- Modo rápido: corrida de demostración (≈ 1–2 min) para probar o presentar ----
MODO_RAPIDO = False            # True: 1 SNN de 12 épocas, 1 bosque, 5 redes aleatorias y 1 tamaño de celda
if MODO_RAPIDO:
    NSIM_NULOS, REPS_P1, TAMANOS_CELDA = 5, 5, [0.5]
    SEMILLAS_SNN, SEMILLAS_RF, SNN_EPOCAS = (1,), (1,), 12

# ---- Escenarios a simular en el chunk D (nombre, M, lat, lon, profundidad km, pisos) ----
ESCENARIOS_SIM = [
    ("10-ago-2026 San José del Palmar (SGC)", 7.4, 4.99, -76.29, 105, 5),
    ("Centroide SWIFT 2026 (Mw 7,5)",          7.5, 4.40, -76.50, 100, 5),
    ("Tipo Tuluá 1925",                         6.1, 3.96, -76.31, 120, 5),
    ("Hipotético: intraplaca bajo Cali",        7.0, 3.45, -76.53, 100, 5),
    ("Hipotético: M6,5 a 150 km de profundidad", 6.5, 4.20, -76.40, 150, 7),
]

np.set_printoptions(suppress=True, precision=4)
plt.rcParams.update({"figure.figsize": (9, 5), "axes.grid": True, "grid.color": "#e5e8e8", "axes.titleweight": "bold"})
rng = np.random.default_rng(SEMILLA)

def mostrar(x):
    """display() en la ventana interactiva; print() al correr como script."""
    if INTERACTIVO:
        from IPython.display import display; display(x)
    else:
        print(x)

def haversine(lat1, lon1, lat2, lon2):
    """Distancia en km sobre la esfera (también se usa en las partes B, C y D)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def ver():
    """Muestra la figura en modo interactivo; en script solo la cierra (ya quedó guardada en salidas/)."""
    plt.show() if INTERACTIVO else plt.close("all")

from matplotlib.collections import PolyCollection
def dibujar_geojson(ax, ruta, color="#f2f3f4", borde="#b3bfc4", lw=0.6, zorder=0):
    """Dibuja los polígonos de un GeoJSON con matplotlib puro (no necesita geopandas). Devuelve el GeoJSON o None."""
    try:
        g = json.load(open(ruta, encoding="utf-8"))
    except Exception as e:
        print("Mapa base no disponible:", e); return None
    anillos = []
    for f in g["features"]:
        geom = f["geometry"]
        for poli in ([geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]):
            anillos.append(np.asarray(poli[0])[:, :2])          # anillo exterior de cada polígono
    ax.add_collection(PolyCollection(anillos, facecolors=color, edgecolors=borde, linewidths=lw, zorder=zorder))
    ax.autoscale_view()
    return g

print("Datos:", DATOS); print("Salidas:", SALIDAS); print("Modo interactivo:", INTERACTIVO)


# %% [markdown]
# ## Hoja de ruta: del dato al mapa de riesgo (7 pasos)
#
# | Paso | Qué se hace | Chunks | ¿Se entrena? |
# |---|---|---|---|
# | 1 | Datos y EDA: 60 000 escenarios simulados (sismo → suelo → clase de riesgo) | B1–B2, EDA 1–5 | No |
# | 2 | **SNN** (red auto-normalizada) | B3–B4 | **Sí** (3 semillas) |
# | 3 | **Bosque aleatorio** (línea base) | B5 | **Sí** (3 semillas) |
# | 4 | Comparar SNN y bosque en las clases Alto y Muy alto (pregunta 2) | B6 | No |
# | 5 | Mapa de probabilidad de riesgo por microzona | B7 | No |
# | 6 | Red sísmica de pequeño mundo y generadores de sismos (pregunta 1) | A1–A6 | No (se simula) |
# | 7 | **La caminata aleatoria genera sismos y la SNN ya entrenada los evalúa** | G | No (solo predice) |
#
# Los pasos 2 y 3 son los únicos que entrenan. La caminata aleatoria (paso 7) viene al final: usa la SNN tal como quedó.
# `MODO_RAPIDO = True` en el chunk P deja todo el recorrido en 1–2 minutos.

# %% [markdown]
# ## Fundamentos matemáticos (resumen)
# ### 1.1 Ley de Gutenberg-Richter
# El número de sismos con magnitud mayor o igual a $M$ decrece exponencialmente:
# $$\log_{10} N(\ge M) = a - b\,M$$
# Con magnitud de completitud $M_c$ y bins de ancho $\Delta M$, el estimador de máxima verosimilitud de Aki (1965) es
# $$\hat b = \frac{\log_{10} e}{\bar M - (M_c - \Delta M/2)}.$$
#
# ### 1.2 Red sísmica (Abe y Suzuki; León, Valdivia y Bucheli, 2018)
# El espacio se divide en celdas. Cada celda con sismos es un **nodo** y cada par de sismos **consecutivos en el tiempo** crea una **arista** entre sus celdas. Medidas:
#
# - coeficiente de agrupamiento $C=\frac{1}{N}\sum_i \frac{2\,e_i}{k_i(k_i-1)}$, donde $e_i$ es el número de enlaces entre los $k_i$ vecinos de $i$;
# - longitud media de camino $L$ en el componente gigante;
# - índice de **mundo pequeño** $S=\dfrac{C/C_r}{L/L_r}$, con $C_r$ y $L_r$ de redes aleatorias de igual número de nodos y enlaces. Si $S>1$, la red es de mundo pequeño.
#
# ### 1.3 Dos generadores de sismos (pregunta 1)
# - **Poisson independiente:** cada sismo cae en la celda $j$ con probabilidad $\pi_j$ (frecuencia observada), independiente del anterior; los tiempos entre eventos son exponenciales: $\Delta t\sim \text{Exp}(\lambda)$, con coeficiente de variación $CV=1$.
# - **Caminata aleatoria sobre la red:** cadena de Markov con $P(j\mid i)=\dfrac{n_{ij}}{\sum_k n_{ik}}$, donde $n_{ij}$ cuenta las transiciones observadas $i\to j$. Los tiempos se remuestrean de los observados según el tipo de paso (misma celda o celda distinta), lo que conserva el agrupamiento de réplicas ($CV>1$).
#
# ### 1.4 Del sismo al riesgo por zona (cadena fuente → trayectoria → sitio)
# $$\ln Sa_{sitio}(T) = \underbrace{\ln Sa_{roca}(M, R, h, T)}_{\text{GMPE intraplaca}} + \underbrace{\ln AF_z(T)}_{\text{amplificación de la zona } z} + \varepsilon,\qquad
# DI=\frac{Sa_{sitio}(T_b)}{Sa_{ref}(T_b)},\quad T_b = 0{,}1\,N_{pisos}$$
# Clases: **Bajo** $DI0\\ \alpha\,(e^{z}-1) & z\le 0\end{cases},\qquad \lambda\approx 1{,}0507,\ \alpha\approx 1{,}6733$$
# Con pesos inicializados como $W\sim\mathcal N(0, 1/n_{in})$ (LeCun), las activaciones convergen a **media 0 y varianza 1** capa tras capa, sin *batch normalization*.
#
# **AlphaDropout** apaga neuronas poniéndolas en $\alpha'=-\lambda\alpha$ (no en 0) y corrige con una transformación afín para conservar media y varianza:
# $$\tilde h = a\,\big(h\,d + \alpha'(1-d)\big) + b,\quad d\sim\text{Bernoulli}(q),\quad a=\big(q+\alpha'^2 q(1-q)\big)^{-1/2},\quad b=-a(1-q)\alpha'.$$
#
# **Salida y pérdida:** $\hat p = \text{softmax}(W_L h + b_L)$ y entropía cruzada ponderada por clase,
# $\mathcal L = -\frac{1}{\sum_i w_i}\sum_i w_i \log \hat p_{i,y_i}$.
#
# **Aprendizaje:** el mismo gradiente descendente de `GradienteLearning.nb`, $\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal L$, pero con el optimizador **Adam** y gradientes calculados por **retropropagación** (regla de la cadena capa por capa).
#
# ### 1.6 Métricas
# $F1_c=\dfrac{2\,P_c R_c}{P_c+R_c}$ por clase; **Brier** $=\frac{1}{n}\sum (\hat p_i - y_i)^2$ para la probabilidad de riesgo Alto o Muy alto (calibración).

# %% [markdown]
# ## Parte 1 · B) Red neuronal auto-normalizada para la zonificación de Cali (pregunta 2)

# %% [markdown]
# ## B1) Lo que pasó en Cali el 10 de agosto de 2026
# Registros del Informe #1 Univalle–OSSO (2026): 7 estaciones en 6 microzonas.

# %% [markdown]
# > 📘 **B1 · Estaciones de Cali 2026.** Carga los registros de las 7 estaciones acelerográficas de Cali del sismo del 10 de agosto de 2026 (Informe #1 Univalle–OSSO). `PGA_g` es la aceleración máxima del suelo, en fracciones de la gravedad; `Sa05`, `Sa10` y `Sa20` son la aceleración espectral a 0,5, 1 y 2 segundos.
# >
# > 🔎 **Qué mirar:** Las estaciones sobre suelos blandos (piedemonte, abanicos, llanura) registraron más aceleración que las de roca.

# %% B1 · Estaciones de Cali 2026
est = pd.read_csv(DATOS / "estaciones_cali_2026.csv")
est["PGA_g"] = est[["PGA_EW_g", "PGA_NS_g"]].max(axis=1)
mostrar(est[["estacion", "zona", "suelo_descripcion", "T0_min", "T0_max", "PGA_g", "Sa05_g", "Sa10_g", "Sa20_g"]])

# %% [markdown]
# > 📘 **B1 · Mapa estaciones y colapsos.** **Mapa** de las comunas con las estaciones (tamaño = PGA) y los colapsos registrados, y barras de PGA por estación comparadas con la roca de Trujillo (0,13 g a 86 km).
# >
# > 🔎 **Qué mirar:** Cali, a unos 175 km, superó a una estación en roca mucho más cercana: es el efecto del suelo. Es contexto observado, no una predicción.

# %% B1 · Mapa estaciones y colapsos
try:
    col = json.load(open(DATOS / "edificios_colapsados_cali.json", encoding="utf-8"))
    pts = pd.DataFrame([p for p in col["puntos"] if p.get("lat") and 3.2 < p["lat"] < 3.6])
except Exception as e:
    pts = pd.DataFrame(); print("Registro de colapsos no disponible:", e)

COLOR_ZONA = {"Zona 1": "#27ae60", "Zona 3": "#c0392b", "Zona 4A": "#f39c12", "Zona 4C": "#8e44ad", "Zona 4D": "#2c3e50", "Zona 6": "#3498db"}
fig, axs = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1, 1.15]})
dibujar_geojson(axs[0], DATOS / "comunas_cali.geojson")                     # comunas de Cali (mapa base)
if len(pts): axs[0].scatter(pts.lon, pts.lat, marker="x", c="#555", s=25, label=f"Colapsos registrados ({len(pts)})")
for _, e in est.iterrows():
    axs[0].scatter(e.lon, e.lat, s=200 + 3000 * e.PGA_g, color=COLOR_ZONA[e.zona], edgecolor="k", zorder=3)
    axs[0].annotate(f"{e.estacion}\n{e.PGA_g:.2f} g", (e.lon, e.lat), xytext=(7, 5), textcoords="offset points", fontsize=8)
axs[0].set_title("Estaciones (tamaño = PGA) y colapsos"); axs[0].legend(loc="lower right"); axs[0].set_aspect("equal")
o = est.sort_values("PGA_g")
axs[1].barh(o.estacion + " · " + o.zona, o.PGA_g, color=[COLOR_ZONA[z] for z in o.zona])
axs[1].axvline(0.133, c="k", ls="--"); axs[1].text(0.136, 0.2, "Trujillo, roca a 86 km: 0,13 g", fontsize=9)
axs[1].set_xlabel("PGA horizontal (g)"); axs[1].set_title("Cali (~175 km) superó a la roca de Trujillo (86 km)")
plt.tight_layout(); plt.savefig(SALIDAS / "B1_cali_2026.png", dpi=150); ver()

# %% [markdown]
# ## B2) Escenarios simulados (datos de entrenamiento)
# `escenarios_cali_entrenamiento.csv` tiene **10 000 sismos intraplaca × 6 microzonas = 60 000 filas**. Se generaron con `escenarios_cali.py`, que usa las GMPE de OpenQuake: BC Hydro 2016 y Zhao 2006. Cada fila es un sismo visto desde una microzona.

# %% [markdown]
# > 📘 **B2 · Cargar escenarios simulados.** Lee el dataset de entrenamiento: 10 000 sismos simulados × 6 microzonas = 60 000 filas. Cada fila tiene el sismo (M, profundidad, distancia, azimut), el suelo de la zona, el número de pisos y la clase de riesgo calculada con el índice de demanda DI.
# >
# > 🔎 **Qué mirar:** Las clases están muy desbalanceadas y la demanda crece con la magnitud.

# %% B2 · Cargar escenarios simulados
esc = pd.read_csv(DATOS / "escenarios_cali_entrenamiento.csv")
CLASES = ["Bajo", "Moderado", "Alto", "Muy alto"]
print(esc.shape); mostrar(esc.head())
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
esc.clase.value_counts().reindex(CLASES).plot.bar(ax=axs[0], color=["#27ae60", "#f1c40f", "#e67e22", "#c0392b"]); axs[0].set_title("Clases (desbalanceadas)")
axs[1].scatter(esc.M, esc.DI, s=2, alpha=0.15, c="#2c3e50"); axs[1].set_yscale("log"); axs[1].axhline(1, c="r", ls="--")
axs[1].set_xlabel("Magnitud"); axs[1].set_ylabel("Índice de demanda DI"); axs[1].set_title("La demanda crece con la magnitud")
(pd.crosstab(esc.zona, esc.clase, normalize="index")[CLASES] * 100).plot.barh(stacked=True, ax=axs[2], color=["#27ae60", "#f1c40f", "#e67e22", "#c0392b"])
axs[2].set_xlabel("%"); axs[2].set_title("Clases por microzona"); axs[2].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(SALIDAS / "B2_escenarios.png", dpi=150); ver()

# %% [markdown]
# ## EDA corto del dataset de escenarios (antes de entrenar)
# Cinco chequeos: calidad, distribuciones, balance de clases, relaciones con la demanda y alertas para el modelo.
# Todo usa `esc` (cargado arriba) y no modifica los datos.

# %% [markdown]
# > 📘 **EDA 1 · Calidad: tamaño, nulos, rangos y coherencia.** Chequeo de calidad: tamaño, tipos, nulos, duplicados, rangos de cada variable y coherencia entre la clase y los umbrales de DI (0,25 / 0,5 / 1).
# >
# > 🔎 **Qué mirar:** 0 nulos, 0 duplicados y 100 % de coherencia. Si algo falla aquí, no se debe entrenar.

# %% EDA 1 · Calidad: tamaño, nulos, rangos y coherencia
print(f"Filas × columnas: {esc.shape} | sismos simulados: {esc.escenario.nunique():,} | filas por sismo: {sorted(int(n) for n in esc.groupby('escenario').size().unique())}")
calidad = pd.DataFrame({"tipo": esc.dtypes.astype(str), "nulos": esc.isna().sum(), "únicos": esc.nunique(),
                        "mín": esc.min(numeric_only=True), "mediana": esc.median(numeric_only=True), "máx": esc.max(numeric_only=True)})
mostrar(calidad.round(3))
print("Duplicados:", int(esc.duplicated().sum()), "| infinitos:", int(np.isinf(esc.select_dtypes("number")).sum().sum()))
clase_de_DI = pd.cut(esc.DI, [-np.inf, 0.25, 0.5, 1, np.inf], right=False, labels=CLASES).astype(str)
print(f"Clase coherente con los umbrales de DI (0,25 / 0,5 / 1): {(clase_de_DI == esc.clase).mean() * 100:.1f} %")

# %% [markdown]
# > 📘 **EDA 2 · Distribuciones de las variables clave.** Histogramas de las variables clave: magnitud y profundidad (una por sismo), distancia, pisos, ln PGA y log10 DI.
# >
# > 🔎 **Qué mirar:** La magnitud decae tipo Gutenberg-Richter; hay un pico en 50 km de profundidad (límite inferior de la simulación); los pisos son uniformes.

# %% EDA 2 · Distribuciones de las variables clave
fig, axs = plt.subplots(2, 3, figsize=(16, 8))
axs[0, 0].hist(esc.drop_duplicates("escenario").M, bins=30, color="#2c3e50"); axs[0, 0].set_yscale("log")
axs[0, 0].set_title("Magnitud por sismo (decae tipo G-R)"); axs[0, 0].set_xlabel("M")
axs[0, 1].hist(esc.drop_duplicates("escenario").prof_km, bins=30, color="#2c3e50"); axs[0, 1].set_title("Profundidad focal (km)"); axs[0, 1].set_xlabel("km")
axs[0, 2].hist(esc.repi_km, bins=40, color="#2c3e50"); axs[0, 2].set_title("Distancia epicentral a Cali (km)"); axs[0, 2].set_xlabel("km")
esc.pisos.value_counts().sort_index().plot.bar(ax=axs[1, 0], color="#2c3e50"); axs[1, 0].set_title("Número de pisos"); axs[1, 0].set_xlabel("pisos")
axs[1, 1].hist(esc.lnPGA, bins=40, color="#8e44ad"); axs[1, 1].set_title("ln PGA (g)"); axs[1, 1].set_xlabel("ln PGA")
axs[1, 2].hist(np.log10(esc.DI), bins=40, color="#c0392b"); axs[1, 2].axvline(0, c="k", ls="--", lw=1)
axs[1, 2].set_title("log10 DI (0 = espectro de diseño)"); axs[1, 2].set_xlabel("log10 DI")
plt.tight_layout(); plt.savefig(SALIDAS / "EDA2_distribuciones.png", dpi=150); ver()

# %% [markdown]
# > 📘 **EDA 3 · Balance de clases.** Porcentaje de cada clase, en total y por microzona.
# >
# > 🔎 **Qué mirar:** Alto y Muy alto son una minoría. Por eso se usan pesos de clase y se evalúa con F1, no con exactitud.

# %% EDA 3 · Balance de clases (la métrica del modelo exige mirarlo)
bal = pd.DataFrame({"filas": esc.clase.value_counts().reindex(CLASES)})
bal["%"] = (bal.filas / bal.filas.sum() * 100).round(1)
mostrar(bal)
print(f"Razón mayoritaria / minoritaria: {bal.filas.max() / bal.filas.min():.1f}:1 | Alto + Muy alto = {bal.loc[['Alto', 'Muy alto'], '%'].sum():.1f} % de las filas")
mostrar((pd.crosstab(esc.zona, esc.clase, normalize="index")[CLASES] * 100).round(1))

# %% [markdown]
# > 📘 **EDA 4 · Relaciones con la demanda.** Relación de cada variable con la demanda: correlación de Spearman con ln(DI), demanda por microzona y atenuación con la distancia.
# >
# > 🔎 **Qué mirar:** Más magnitud y más espesor de suelo → más riesgo; más distancia y más profundidad → menos. La Zona 3 (piedemonte) es la más expuesta y la Zona 1 (roca) la menos.

# %% EDA 4 · Relaciones con la demanda
ent = ["M", "prof_km", "repi_km", "T0_rep", "esp_terciario_m", "esp_basamento_m", "pisos"]
rho = esc[ent].apply(lambda c: stats.spearmanr(c, np.log(esc.DI))[0]).sort_values()
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
rho.plot.barh(ax=axs[0], color=["#c0392b" if v > 0 else "#2980b9" for v in rho]); axs[0].set_title("Spearman con ln(DI)"); axs[0].axvline(0, c="k", lw=0.8)
orden = esc.groupby("zona").DI.median().sort_values().index
axs[1].boxplot([np.log10(esc.DI[esc.zona == z]) for z in orden], showfliers=False); axs[1].set_xticklabels(orden, rotation=30)
axs[1].axhline(0, c="r", ls="--"); axs[1].set_ylabel("log10 DI"); axs[1].set_title("Demanda por microzona (de menor a mayor mediana)")
hb = axs[2].hexbin(np.log(esc.repi_km), np.log10(esc.DI), gridsize=45, bins="log", cmap="viridis", mincnt=1)
axs[2].axhline(0, c="r", ls="--"); axs[2].set_xlabel("ln distancia epicentral"); axs[2].set_ylabel("log10 DI"); axs[2].set_title("Atenuación con la distancia")
plt.colorbar(hb, ax=axs[2], label="filas (log)"); plt.tight_layout(); plt.savefig(SALIDAS / "EDA4_relaciones.png", dpi=150); ver()

# %% [markdown]
# > 📘 **EDA 5 · Alertas para el entrenamiento.** Alertas antes de entrenar: variables constantes por zona, variables redundantes, fuga de información, truncamiento de la profundidad y escenarios que extrapolan.
# >
# > 🔎 **Qué mirar:** `Tb_s` es igual a `pisos`, el suelo es fijo dentro de cada zona y el escenario «bajo Cali» queda fuera del rango de distancia.

# %% EDA 5 · Alertas para el entrenamiento
print("1) El suelo es constante dentro de cada microzona (solo hay 6 combinaciones distintas):")
mostrar(esc.groupby("zona")[["suelo", "T0_rep", "esp_terciario_m", "esp_basamento_m"]].nunique().max().to_frame("valores distintos por zona").T)
print("2) Pisos y periodo del edificio:", f"corr(pisos, Tb_s) = {esc.pisos.corr(esc.Tb_s):.3f}", "→ Tb_s es redundante (Tb = 0,1·N).")
num = esc[["M", "prof_km", "repi_km", "T0_min", "T0_max", "T0_rep", "esp_terciario_m", "esp_basamento_m", "pisos", "Tb_s"]]
cr = num.corr(method="spearman").abs().where(np.triu(np.ones((len(num.columns),) * 2, dtype=bool), 1)).stack()
print("3) Pares de entradas con |ρ| > 0,95:", [f"{a}~{b} ({v:.2f})" for (a, b), v in cr[cr > 0.95].items()] or "ninguno")
print("4) Fuga de información: lnPGA, lnSA* y DI definen la clase y NO entran como variables (lo verifica un assert en el chunk siguiente).")
print(f"5) Rango simulado: M {esc.M.min():.2f}–{esc.M.max():.2f} | profundidad {esc.prof_km.min():.0f}–{esc.prof_km.max():.0f} km | distancia a Cali {esc.repi_km.min():.0f}–{esc.repi_km.max():.0f} km")
print(f"6) Profundidad: {(esc.drop_duplicates('escenario').prof_km <= esc.prof_km.min() + 0.5).mean() * 100:.1f} % de los sismos cae en el límite inferior de {esc.prof_km.min():.0f} km (truncamiento de la simulación, pico en el histograma).")
for nombre, m, la, lo, pr, _ in ESCENARIOS_SIM:
    d = float(haversine(la, lo, 3.4516, -76.5320))
    fuera = [n for n, v, a, b in [("M", m, esc.M.min(), esc.M.max()), ("profundidad", pr, esc.prof_km.min(), esc.prof_km.max()), ("distancia", d, esc.repi_km.min(), esc.repi_km.max())] if not a <= v <= b]
    print(f"   {nombre[:42]:<42} M{m} · {pr} km · {d:.0f} km →", "EXTRAPOLA en " + ", ".join(fuera) if fuera else "dentro del rango de entrenamiento")

# %% [markdown]
# > 📘 **B2 · Variables, partición por escenario y estandarización.** Arma la matriz de entrada (17 variables: el azimut como seno y coseno, el suelo en *one-hot*). Divide **por sismo** con `GroupShuffleSplit` (70 % entrenamiento, 10 % validación, 20 % prueba), estandariza con la media y la desviación del entrenamiento y calcula pesos de clase N / (K · n_c).
# >
# > 🔎 **Qué mirar:** Los tamaños de cada partición y los pesos: las clases raras pesan mucho más que Bajo.

# %% B2 · Variables, partición por escenario y estandarización
# Variables de entrada: sismo + suelo + edificación. El azimut se codifica como seno y coseno (es circular).
def matriz_X(df):
    X = pd.DataFrame({
        "M": df.M, "prof_km": df.prof_km, "ln_repi": np.log(df.repi_km),
        "az_sin": np.sin(np.radians(df.azimut)), "az_cos": np.cos(np.radians(df.azimut)),
        "T0_min": df.T0_min, "T0_max": df.T0_max, "esp_terciario_m": df.esp_terciario_m, "esp_basamento_m": df.esp_basamento_m,
        "pisos": df.pisos, "Tb_s": df.Tb_s})
    for s in range(6): X[f"suelo_{s}"] = (df.suelo == s).astype(float)
    return X

X_df = matriz_X(esc)
assert not {"lnPGA", "lnSA05", "lnSA10", "lnSA20", "DI"} & set(X_df.columns), "fuga: una salida de la GMPE está entre las entradas"
y = esc.clase.map({c: i for i, c in enumerate(CLASES)}).values; grupos = esc.escenario.values
# Partición por ESCENARIO (las 6 microzonas de un sismo quedan del mismo lado): 70 % entrena, 10 % valida, 20 % prueba
g1 = GroupShuffleSplit(1, test_size=0.2, random_state=SEMILLA); tr_val, te = next(g1.split(X_df, y, grupos))
g2 = GroupShuffleSplit(1, test_size=0.125, random_state=SEMILLA); tr_i, va_i = next(g2.split(X_df.iloc[tr_val], y[tr_val], grupos[tr_val]))
tr, va = tr_val[tr_i], tr_val[va_i]
mu, sd = X_df.iloc[tr].mean().values, X_df.iloc[tr].std().replace(0, 1).values      # estandarizar con estadísticos de entrenamiento
Xs = (X_df.values - mu) / sd
Xtr, Xva, Xte, ytr, yva, yte = Xs[tr], Xs[va], Xs[te], y[tr], y[va], y[te]
peso_clase = len(ytr) / (4 * np.bincount(ytr, minlength=4))     # pesos 'balanceados': N / (K · n_c)
print("Entrena / valida / prueba:", len(tr), len(va), len(te)); print("Pesos de clase:", dict(zip(CLASES, peso_clase.round(2))))

# %% [markdown]
# ## B3) La red auto-normalizada desde cero (NumPy)

# %% [markdown]
# > 📘 **B3 · SNN desde cero.** Programa la red auto-normalizada en NumPy: SELU, inicialización LeCun, AlphaDropout, *forward*, retropropagación (*backward*) y optimizador Adam. Es el equivalente a `SNNnet[0.01, 50, 8]` de Mathematica.
# >
# > 🔎 **Qué mirar:** No produce salida; define la clase `SNN` que se usa en los chunks siguientes.

# %% B3 · SNN desde cero (NumPy)
LAMBDA, ALPHA = 1.0507009873554805, 1.6732632423543772

def selu(z):  return LAMBDA * np.where(z > 0, z, ALPHA * (np.exp(np.minimum(z, 0)) - 1))
def dselu(z): return LAMBDA * np.where(z > 0, 1.0, ALPHA * np.exp(np.minimum(z, 0)))
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

class SNN:
    """Equivalente a SNNnet[p, ancho, profundidad] del cuaderno de clase:
    profundidad × (LinearLayer[ancho] → SELU → AlphaDropout[p]) → LinearLayer[clases] → Softmax."""
    def __init__(self, n_in, n_out, ancho=50, profundidad=8, p_drop=0.01, seed=0):
        self.r = np.random.default_rng(seed); self.p = p_drop
        tam = [n_in] + [ancho] * profundidad + [n_out]
        self.W = [self.r.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(tam[:-1], tam[1:])]   # inicialización LeCun normal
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
                s = self.A * np.where(mask, s, self.a_) + self.B          # AlphaDropout
            self.cache.append((h, z, mask)); h = s
        self.h_last = h
        return softmax(h @ self.W[-1] + self.b[-1])

    def backward(self, P, y, w):
        Y = np.eye(P.shape[1])[y]; g = (P - Y) * (w / w.sum())[:, None]       # d(entropía cruzada ponderada)/d(logits)
        gW = [None] * len(self.W); gb = [None] * len(self.b)
        gW[-1] = self.h_last.T @ g; gb[-1] = g.sum(0); dh = g @ self.W[-1].T
        for l in range(len(self.W) - 2, -1, -1):                              # regla de la cadena, capa por capa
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

# %% [markdown]
# > 📘 **B3 · Verificación del gradiente.** Compara las derivadas de la retropropagación con derivadas numéricas por diferencias centradas, como en `GradienteLearning`.
# >
# > 🔎 **Qué mirar:** El error relativo máximo debe ser menor que 1e-5 → «correcto». Si no, la red está mal programada.

# %% B3 · Verificación del gradiente
# Verificación de la retropropagación con derivadas numéricas (diferencias centradas), como en GradienteLearning
red = SNN(Xtr.shape[1], 4, ancho=8, profundidad=3, p_drop=0.0, seed=1)
Xs_, ys_ = Xtr[:64], ytr[:64]; ws_ = peso_clase[ys_]
P = red.forward(Xs_); gW, gb = red.backward(P, ys_, ws_)
errores_rel = []
for l, (i, j) in [(0, (2, 3)), (1, (4, 1)), (3, (5, 2))]:
    h = 1e-5; w0 = red.W[l][i, j]
    red.W[l][i, j] = w0 + h; Lp = red.perdida(Xs_, ys_, ws_)
    red.W[l][i, j] = w0 - h; Lm = red.perdida(Xs_, ys_, ws_); red.W[l][i, j] = w0
    num = (Lp - Lm) / (2 * h); errores_rel.append(abs(num - gW[l][i, j]) / max(1e-12, abs(num) + abs(gW[l][i, j])))
    print(f"Capa {l}, peso {i, j}: analítico {gW[l][i, j]: .6e} · numérico {num: .6e}")
print("Error relativo máximo:", max(errores_rel), "→ correcto" if max(errores_rel) < 1e-5 else "→ revisar")

# %% [markdown]
# > 📘 **B3 · Demostración de auto-normalización.** Pasa datos aleatorios por 32 capas sin entrenar con SELU, ReLU y tanh, y grafica la media y la varianza de las activaciones en cada capa.
# >
# > 🔎 **Qué mirar:** Con SELU la media se queda cerca de 0 y la varianza cerca de 1: eso es la **auto-normalización**. Con ReLU la varianza se desploma.

# %% B3 · Demostración de auto-normalización
# ¿Por qué 'auto-normalizada'? Se pasan datos aleatorios por 32 capas sin entrenar y se mide media y varianza
Z = np.random.default_rng(0).normal(size=(2000, 50))
def estadisticas(act, init):
    h = Z; med, var = [], []
    for _ in range(32):
        W = np.random.default_rng(len(med)).normal(0, np.sqrt(init / 50), (50, 50)); h = act(h @ W); med.append(h.mean()); var.append(h.var())
    return med, var
relu = lambda z: np.maximum(z, 0)
m_s, v_s = estadisticas(selu, 1.0); m_r, v_r = estadisticas(relu, 1.0); m_t, v_t = estadisticas(np.tanh, 1.0)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
for (m_, v_), n_, c_ in [((m_s, v_s), "SELU + LeCun", "#c0392b"), ((m_r, v_r), "ReLU + LeCun", "#7f8c8d"), ((m_t, v_t), "tanh + LeCun", "#2980b9")]:
    axs[0].plot(m_, label=n_, c=c_, lw=2); axs[1].plot(v_, label=n_, c=c_, lw=2)
axs[0].axhline(0, c="k", ls=":"); axs[1].axhline(1, c="k", ls=":"); axs[1].set_yscale("log")
axs[0].set_title("Media de las activaciones por capa"); axs[1].set_title("Varianza por capa (escala log)")
for a in axs: a.set_xlabel("Capa"); a.legend()
plt.tight_layout(); plt.savefig(SALIDAS / "B3_autonormalizacion.png", dpi=150); ver()
print(f"Capa 32 · SELU: media {m_s[-1]:.3f}, varianza {v_s[-1]:.3f} | ReLU: varianza {v_r[-1]:.2e} | tanh: varianza {v_t[-1]:.3f}")

# %% [markdown]
# ## B4) Entrenamiento (equivalente a `NetTrain`)
# Hiperparámetros del cuaderno de clase, `SNNnet[0.01, 50, 8]`: *dropout* 0,01, 50 neuronas y 8 capas. Mini-lotes de 512, Adam con tasa 10⁻³ y parada temprana según la F1 macro de validación. Se entrenan **3 semillas** para medir la variabilidad.

# %% [markdown]
# > 📘 **B4 · Entrenar SNN.** **Entrena** una SNN por semilla con mini-lotes de 512 y Adam. Al final de cada época mide el F1 macro en validación, guarda los mejores pesos y se detiene si no mejora en `SNN_PACIENCIA` épocas (parada temprana).
# >
# > 🔎 **Qué mirar:** Las curvas: la pérdida baja y el F1 de validación sube y se estabiliza. Si la pérdida de entrenamiento baja pero la de validación sube, hay sobreajuste.

# %% B4 · Entrenar SNN (3 semillas)
def entrenar_snn(seed, epocas=SNN_EPOCAS, lote=SNN_LOTE, lr=SNN_LR, paciencia=SNN_PACIENCIA, verbose=True):
    red = SNN(Xtr.shape[1], 4, ancho=SNN_ANCHO, profundidad=SNN_PROFUNDIDAD, p_drop=SNN_DROPOUT, seed=seed); r = np.random.default_rng(seed)
    hist = []; mejor = (-1, None, 0); w_tr = peso_clase[ytr]
    for ep in range(1, epocas + 1):
        orden = r.permutation(len(ytr))
        for k in range(0, len(orden), lote):
            idx = orden[k:k + lote]; P = red.forward(Xtr[idx], entrenando=True)
            gW, gb = red.backward(P, ytr[idx], w_tr[idx]); red.adam(gW, gb, lr)
        f1v = f1_score(yva, red.predict(Xva), average="macro")
        hist.append(dict(epoca=ep, perdida_ent=red.perdida(Xtr[:8000], ytr[:8000], w_tr[:8000]),
                         perdida_val=red.perdida(Xva, yva, peso_clase[yva]), f1_val=f1v))
        if f1v > mejor[0]: mejor = (f1v, ([w.copy() for w in red.W], [b.copy() for b in red.b]), ep)
        elif ep - mejor[2] >= paciencia: break
    red.W, red.b = [w.copy() for w in mejor[1][0]], [b.copy() for b in mejor[1][1]]
    if verbose: print(f"semilla {seed}: mejor época {mejor[2]}, F1 macro validación {mejor[0]:.3f}")
    return red, pd.DataFrame(hist)

t0 = time.time()
snns, historias = zip(*[entrenar_snn(s) for s in SEMILLAS_SNN])
print(f"Tiempo total: {time.time() - t0:.0f} s")
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
for s, h in zip(SEMILLAS_SNN, historias):
    axs[0].plot(h.epoca, h.perdida_ent, c="#c0392b", alpha=0.4); axs[0].plot(h.epoca, h.perdida_val, c="#2c3e50", alpha=0.7)
    axs[1].plot(h.epoca, h.f1_val, lw=2, label=f"semilla {s}")
axs[0].set_title("Pérdida (rojo: entrenamiento · negro: validación)"); axs[1].set_title("F1 macro en validación"); axs[1].legend()
for a in axs: a.set_xlabel("Época")
plt.tight_layout(); plt.savefig(SALIDAS / "B4_entrenamiento.png", dpi=150); ver()

# %% [markdown]
# ## B5) Línea base: bosque aleatorio

# %% [markdown]
# > 📘 **B5 · Bosque aleatorio.** **Entrena** los bosques aleatorios de la línea base (300 árboles, hojas de al menos 5 ejemplos, pesos de clase balanceados) y grafica la importancia de las variables.
# >
# > 🔎 **Qué mirar:** Qué variables usa más el bosque: magnitud y distancia dominan.

# %% B5 · Bosque aleatorio
# Mathematica: Classify[train, Method -> "RandomForest"]
rfs = [RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=s).fit(Xtr, ytr) for s in SEMILLAS_RF]
imp = pd.Series(rfs[0].feature_importances_, index=X_df.columns).sort_values()
imp.plot.barh(color="#16a085", figsize=(8, 5)); plt.title("Importancia de variables (bosque aleatorio)"); plt.tight_layout()
plt.savefig(SALIDAS / "B5_importancia_rf.png", dpi=150); ver()

# %% [markdown]
# ## B6) Pregunta 2: ¿la SNN supera al bosque aleatorio en las clases Alto y Muy alto?

# %% [markdown]
# > 📘 **B6 · Métricas pregunta 2.** Calcula, en el conjunto de **prueba**, exactitud, F1 por clase, F1 de Alto y Muy alto, F1 macro y Brier para cada modelo y semilla, y resume media ± desviación.
# >
# > 🔎 **Qué mirar:** El F1 de Alto y Muy alto (la pregunta 2). La SNN tiene menos exactitud pero detecta mejor el riesgo alto.

# %% B6 · Métricas pregunta 2
def metricas_modelo(modelo):
    p = modelo.predict(Xte); P = modelo.predict_proba(Xte); f1c = f1_score(yte, p, average=None, labels=[0, 1, 2, 3])
    alto = (yte >= 2).astype(int); p_alto = P[:, 2] + P[:, 3]
    return dict(exactitud=accuracy_score(yte, p), F1_macro=f1c.mean(), F1_Bajo=f1c[0], F1_Moderado=f1c[1], F1_Alto=f1c[2], F1_Muy_alto=f1c[3],
                F1_Alto_y_Muy_alto=(f1c[2] + f1c[3]) / 2, Brier_alto=brier_score_loss(alto, p_alto))
filas = [dict(modelo="SNN", semilla=s, **metricas_modelo(m)) for s, m in zip(SEMILLAS_SNN, snns)] + \
        [dict(modelo="Bosque aleatorio", semilla=s, **metricas_modelo(m)) for s, m in zip(SEMILLAS_RF, rfs)]
tabla_P2 = pd.DataFrame(filas)
resumen_P2 = tabla_P2.drop(columns="semilla").groupby("modelo").agg(["mean", "std"]).round(3)
mostrar(resumen_P2)

# %% [markdown]
# > 📘 **B6 · Bootstrap SNN − RF.** Remuestrea los sismos de prueba 500 veces (bootstrap pareado por escenario) y calcula la diferencia de F1 SNN − bosque en cada remuestreo.
# >
# > 🔎 **Qué mirar:** Si el intervalo de confianza del 95 % no incluye el 0, la diferencia es significativa.

# %% B6 · Bootstrap SNN − RF
# Intervalo de confianza de la diferencia (SNN − RF) en F1 de Alto y Muy alto: bootstrap pareado por ESCENARIO
p_snn = snns[0].predict(Xte); p_rf = rfs[0].predict(Xte); g_te = grupos[te]
esc_unicos = np.unique(g_te); pos = pd.Series(np.arange(len(g_te))).groupby(g_te).apply(np.array).to_dict()
r = np.random.default_rng(11); dif = []
for _ in range(500):
    idx = np.concatenate([pos[g] for g in r.choice(esc_unicos, len(esc_unicos))])
    f_s = f1_score(yte[idx], p_snn[idx], labels=[2, 3], average="macro"); f_r = f1_score(yte[idx], p_rf[idx], labels=[2, 3], average="macro")
    dif.append(f_s - f_r)
li, ls_ = np.percentile(dif, [2.5, 97.5])
print(f"Diferencia F1(Alto, Muy alto) SNN − RF = {np.mean(dif):+.3f}  ·  IC 95 %: [{li:+.3f}, {ls_:+.3f}]")
print("→ La SNN SUPERA al bosque aleatorio" if li > 0 else ("→ El bosque aleatorio es mejor" if ls_ < 0 else "→ No hay diferencia significativa"))

# %% [markdown]
# > 📘 **B6 · Confusión y calibración.** Matrices de confusión normalizadas de los dos modelos y diagrama de confiabilidad (calibración) de la probabilidad de Alto o Muy alto.
# >
# > 🔎 **Qué mirar:** La diagonal son los aciertos. En la calibración, la curva ideal es la diagonal punteada: la SNN tiende a sobrestimar la probabilidad (por los pesos de clase).

# %% B6 · Confusión y calibración
fig, axs = plt.subplots(1, 3, figsize=(18, 5.2))
for ax, (nom, p) in zip(axs[:2], [("SNN", p_snn), ("Bosque aleatorio", p_rf)]):
    cm = confusion_matrix(yte, p, normalize="true")
    ax.imshow(cm, cmap="Reds", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASES); ax.set_yticks(range(4)); ax.set_yticklabels(CLASES)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real"); ax.set_title(f"Matriz de confusión · {nom}"); ax.grid(False)
# Diagrama de confiabilidad (calibración) para P(Alto o Muy alto)
alto = (yte >= 2).astype(int)
for nom, m, c in [("SNN", snns[0], "#c0392b"), ("Bosque aleatorio", rfs[0], "#16a085")]:
    pa = m.predict_proba(Xte)[:, 2:].sum(1); bins = np.linspace(0, 1, 11); k = np.digitize(pa, bins) - 1
    xs_ = [pa[k == i].mean() for i in range(10) if (k == i).sum() > 30]; ys_ = [alto[k == i].mean() for i in range(10) if (k == i).sum() > 30]
    axs[2].plot(xs_, ys_, "o-", c=c, lw=2, label=f"{nom} (Brier {brier_score_loss(alto, pa):.3f})")
axs[2].plot([0, 1], [0, 1], "k--", label="Calibración perfecta"); axs[2].set_xlabel("Probabilidad predicha de Alto o Muy alto")
axs[2].set_ylabel("Frecuencia observada"); axs[2].set_title("¿Las probabilidades son confiables?"); axs[2].legend()
plt.tight_layout(); plt.savefig(SALIDAS / "B6_pregunta2.png", dpi=150); ver()

# %% [markdown]
# > **Nota.** Los pesos de clase favorecen la detección de las clases altas (*recall*) a costa de probabilidades algo infladas. Si se requiere usar la probabilidad tal cual, se puede recalibrar con regresión isotónica sobre el conjunto de validación.

# %% [markdown]
# ## B7) Zonificación probabilística de Cali

# %% [markdown]
# > 📘 **B7 · Zonificación probabilística.** Define la función `escenario(M, lat, lon, prof, pisos)`, que da la probabilidad de cada clase por microzona, y construye el **mapa de calor** de P(Alto o Muy alto) por microzona y rango de magnitud (edificios de 4 a 7 pisos).
# >
# > 🔎 **Qué mirar:** Es el resultado central: cómo sube el riesgo con la magnitud y qué zonas son más sensibles.

# %% B7 · Zonificación probabilística
ZONAS = esc.groupby("zona")[["T0_min", "T0_max", "esp_terciario_m", "esp_basamento_m", "suelo"]].first()
CENTRO = est.groupby("zona")[["lat", "lon"]].mean()           # ubicación de cada microzona (estaciones)
NOMBRE = {"Zona 1": "Cerros (roca)", "Zona 3": "Piedemonte", "Zona 4A": "Abanico medio", "Zona 4C": "Abanico de Cañaveralejo",
          "Zona 4D": "Abanico de Meléndez y Lili", "Zona 6": "Llanura aluvial"}

def escenario(M, lat, lon, prof, pisos=5, modelos=snns):
    """Probabilidad de cada clase de riesgo por microzona para un sismo dado (promedio del ensamble de SNN)."""
    filas = []
    for z, r_ in ZONAS.iterrows():
        zl, zo = CENTRO.loc[z]
        filas.append(dict(escenario=0, zona=z, M=M, prof_km=prof, repi_km=haversine(lat, lon, zl, zo),
                          azimut=np.degrees(np.arctan2(lon - zo, lat - zl)) % 360, pisos=pisos, Tb_s=0.1 * pisos, **r_.to_dict()))
    d = pd.DataFrame(filas); Xz = (matriz_X(d).values - mu) / sd
    P = np.mean([m.predict_proba(Xz) for m in modelos], axis=0)
    out = pd.DataFrame(P, columns=CLASES, index=d.zona); out["P(Alto o Muy alto)"] = P[:, 2] + P[:, 3]
    out["clase"] = [CLASES[i] for i in P.argmax(1)]; return out.round(3)

# Mapa de probabilidad: P(Alto o Muy alto) por microzona y magnitud (escenarios de prueba, edificios de 4 a 7 pisos)
d_te = esc.iloc[te].copy(); d_te["p_alto"] = np.mean([m.predict_proba(Xte)[:, 2:].sum(1) for m in snns], axis=0)
d_te = d_te[d_te.pisos.between(4, 7)]
d_te["Mbin"] = pd.cut(d_te.M, [5.5, 6.0, 6.5, 7.0, 7.5, 8.0], labels=["5,5–6,0", "6,0–6,5", "6,5–7,0", "7,0–7,5", "7,5–7,9"])
Pz = d_te.groupby(["zona", "Mbin"], observed=True).p_alto.mean().unstack(); Pz = Pz.loc[Pz.mean(1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(11, 4.8))
im = ax.imshow(Pz.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
for i in range(Pz.shape[0]):
    for j in range(Pz.shape[1]): ax.text(j, i, f"{100 * Pz.values[i, j]:.0f} %", ha="center", va="center", color="white" if Pz.values[i, j] > 0.55 else "black")
ax.set_yticks(range(len(Pz))); ax.set_yticklabels([f"{z} · {NOMBRE[z]}" for z in Pz.index]); ax.set_xticks(range(Pz.shape[1])); ax.set_xticklabels(Pz.columns)
ax.set_xlabel("Magnitud del sismo intraplaca"); ax.set_title("SNN: probabilidad de riesgo Alto o Muy alto (edificios de 4 a 7 pisos)"); ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.03); plt.tight_layout(); plt.savefig(SALIDAS / "B7_zonificacion_probabilistica.png", dpi=150); ver()

# %% [markdown]
# > 📘 **B7 · Escenario tipo 2026 y mapa.** Aplica la SNN al sismo tipo 10-ago-2026 (M7,4 a 103 km) y lo compara con la clase observada. Dibuja el **mapa** de Cali con la probabilidad por microzona.
# >
# > 🔎 **Qué mirar:** El orden de las zonas. Ojo: la comparación es **circular**, porque la amplificación se calibró con ese mismo sismo.

# %% B7 · Escenario tipo 2026 y mapa
# Escenario tipo 10-ago-2026: M7,4, 4,99° N, 76,29° O, 103 km, edificio de 5 pisos
e2026 = escenario(7.4, 4.99, -76.29, 103, pisos=5)
obs_2026 = {"Zona 3": "Muy alto", "Zona 4C": "Alto", "Zona 6": "Alto", "Zona 4D": "Alto / Moderado", "Zona 4A": "Moderado", "Zona 1": "Bajo"}
e2026["clase observada (registros 2026)"] = [obs_2026[z] for z in e2026.index]
mostrar(e2026)

fig, ax = plt.subplots(figsize=(8, 9))
dibujar_geojson(ax, DATOS / "comunas_cali.geojson")
if len(pts): ax.scatter(pts.lon, pts.lat, marker="x", c="#555", s=22, label="Colapsos registrados")
cmap = plt.cm.Reds
for z, r_ in e2026.iterrows():
    la, lo = CENTRO.loc[z]; p = r_["P(Alto o Muy alto)"]
    ax.scatter(lo, la, s=1400, color=cmap(0.15 + 0.85 * p), edgecolor="k", zorder=3)
    ax.annotate(f"{z}\n{100 * p:.0f} %", (lo, la), ha="center", va="center", fontsize=8, fontweight="bold", color="white" if p > 0.6 else "black", zorder=4)
ax.set_aspect("equal"); ax.legend(loc="lower right")
ax.set_title("Escenario M7,4 (tipo 10-ago-2026), edificio de 5 pisos\nP(riesgo Alto o Muy alto) por microzona")
plt.tight_layout(); plt.savefig(SALIDAS / "B7_mapa_escenario_2026.png", dpi=150); ver()

# %% [markdown]
# > **Advertencia.** La comparación con 2026 es **circular**, porque la amplificación del generador se calibró con este mismo sismo. Validar de verdad exige registros de **otros** sismos de la Red Acelerográfica de Cali. Los círculos marcan la ubicación de las estaciones; el mapa por polígonos requiere el shapefile de la microzonificación 2005.

# %% [markdown]
# > 📘 **B7 · Probar un escenario propio.** Espacio libre para probar un sismo: cambia magnitud, ubicación, profundidad y pisos.
# >
# > 🔎 **Qué mirar:** Cómo cambia la tabla al mover un parámetro.

# %% B7 · Probar un escenario propio
# Prueba un escenario propio: cambia magnitud, ubicación, profundidad y pisos
mostrar(escenario(M=6.5, lat=3.96, lon=-76.31, prof=120, pisos=7))      # tipo Tuluá 1925, edificio de 7 pisos

# %% [markdown]
# ## Parte 2 · A) La sismicidad como red compleja (pregunta 1)
# Si EJECUTAR_PARTE_A = False, se saltan los chunks A y la exportación de la red.

# %% [markdown]
# ## A1) Cargar el catálogo USGS

# %% [markdown]
# > 📘 **A1 · Cargar catálogo USGS.** Carga el catálogo USGS de la clase (9 009 sismos) y lo ordena por tiempo.
# >
# > 🔎 **Qué mirar:** Fechas y columnas del catálogo.

# %% A1 · Cargar catálogo USGS
# Mathematica: rawData = Import["catalogo-usgs-20210119.csv", "Data"]
cat = pd.read_csv(DATOS / "catalogo-usgs-20210119.csv", parse_dates=["time"])
cat = cat.dropna(subset=["time", "latitude", "longitude", "depth", "mag"]).sort_values("time").reset_index(drop=True)
print(cat.shape, cat.time.min().date(), "→", cat.time.max().date())
mostrar(cat[["time", "latitude", "longitude", "depth", "mag", "magType", "place"]].head())

# %% [markdown]
# > 📘 **A1 · Filtro de la clase y mapa de epicentros.** Aplica el filtro de la clase (latitud < 6,2°, desde 1977, M ≥ 4) y dibuja el **mapa de epicentros** con la profundidad en color, más el Valle del Cauca como referencia.
# >
# > 🔎 **Qué mirar:** Los sismos profundos (intraplaca) bajo el occidente colombiano y los tres rangos de profundidad de la clase.

# %% A1 · Filtro de la clase y mapa de epicentros
if EJECUTAR_PARTE_A:
    # Mismo filtro de la clase: al sur del nido de Bucaramanga (lat < 6,2°) y, como León et al. (2018),
    # desde 1977 y con M >= 4 (catálogo más completo)
    # Mathematica: filtrarAlSurDelNido[data_] := Select[data, #[[2]] < 6.2 &]
    sur = cat[(cat.latitude < 6.2) & (cat.time >= "1977-01-01") & (cat.mag >= 4.0)].reset_index(drop=True)
    print("Eventos al sur de 6,2° N, 1977–2021, M ≥ 4:", len(sur))

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    dibujar_geojson(axs[0], DATOS / "municipios_valle.geojson", color="none", borde="#2c3e50", lw=0.6, zorder=3)   # Valle del Cauca
    sc = axs[0].scatter(sur.longitude, sur.latitude, c=sur.depth, s=4 + (sur.mag - 3.5) ** 3, cmap="viridis_r", alpha=0.6)
    axs[0].plot(-76.532, 3.452, marker="*", ms=18, color="red", mec="white", label="Cali")
    fig.colorbar(sc, ax=axs[0], label="Profundidad (km)"); axs[0].legend(); axs[0].set_aspect("equal")
    axs[0].set_title("Epicentros USGS (lat < 6,2°, M ≥ 4)"); axs[0].set_xlabel("Longitud"); axs[0].set_ylabel("Latitud")
    axs[1].hist(sur.depth, bins=60, color="#8e44ad"); axs[1].axvline(30, ls="--", c="k"); axs[1].axvline(100, ls="--", c="k")
    axs[1].set_title("Profundidad: bins de la clase (≤30, 30–100, >100 km)"); axs[1].set_xlabel("km")
    plt.tight_layout(); plt.savefig(SALIDAS / "A1_catalogo.png", dpi=150); ver()

# %% [markdown]
# ## A2) Ley de Gutenberg-Richter

# %% [markdown]
# > 📘 **A2 · Gutenberg-Richter.** Estima el valor *b* de Gutenberg-Richter por máxima verosimilitud de Aki, con magnitud de completitud Mc = 4,3.
# >
# > 🔎 **Qué mirar:** El *b* local frente al 0,92 nacional del artículo. Un *b* menor significa proporcionalmente más sismos grandes.

# %% A2 · Gutenberg-Richter
if EJECUTAR_PARTE_A:
    def b_aki(m, mc, dm=0.1):
        m = np.asarray(m); m = m[m >= mc - 1e-9]
        return np.log10(np.e) / (m.mean() - (mc - dm / 2)), len(m)

    mags = sur.mag.round(1).values
    mc = 4.3   # completitud aproximada: máximo de la distribución no acumulada (ver gráfica)
    b_obs, n_b = b_aki(mags, mc)
    grid = np.round(np.arange(4.0, mags.max() + 0.1, 0.1), 1)
    N_acum = np.array([(mags >= g - 1e-9).sum() for g in grid])
    a_obs = np.log10(n_b) + b_obs * mc

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    axs[0].bar(grid, [(mags == g).sum() for g in grid], width=0.09, color="#bbb"); axs[0].axvline(mc, c="r", ls="--", label=f"Mc = {mc}")
    axs[0].set_title("Distribución no acumulada"); axs[0].legend()
    axs[1].semilogy(grid, N_acum, "o", c="#2c3e50", ms=4, label="Observado N(≥M)")
    xs = np.linspace(mc, mags.max(), 30); axs[1].semilogy(xs, 10 ** (a_obs - b_obs * xs), c="#c0392b", lw=2, label=f"G-R: b = {b_obs:.2f}")
    axs[1].set_xlabel("Magnitud"); axs[1].legend(); axs[1].set_title("Gutenberg-Richter (máxima verosimilitud de Aki)")
    plt.tight_layout(); plt.savefig(SALIDAS / "A2_gutenberg_richter.png", dpi=150); ver()
    print(f"b = {b_obs:.3f} con {n_b} eventos (León et al. 2018 reportan b = 0,92 para toda Colombia)")

# %% [markdown]
# ## A3) Red sísmica con celdas 3D (método de la clase)
# Celdas de 0,25° (≈ 28 km) con origen en (−5,99°, −85°) y tres bins de profundidad, como en `NetToyProblem.nb`.

# %% [markdown]
# > 📘 **A3 · Red sísmica 3D.** Construye la red sísmica (Abe–Suzuki): cada celda de 0,25° × rango de profundidad es un nodo y cada par de sismos consecutivos crea un enlace entre sus celdas. Calcula nodos, enlaces, grado medio, componentes, C y L.
# >
# > 🔎 **Qué mirar:** C (agrupamiento) y L (camino medio) de la red real.

# %% A3 · Red sísmica 3D
if EJECUTAR_PARTE_A:
    TAM_CELDA, LAT0, LON0 = 0.25, -5.99, -85.0

    def celda3d(lat, lon, prof):
        # Mathematica: GetCellID3D[lat_, lon_, depth_]
        i = int(np.floor((lat - LAT0) / TAM_CELDA)); j = int(np.floor((lon - LON0) / TAM_CELDA))
        k = 1 if prof <= 30 else (2 if prof <= 100 else 3)
        return f"{i}_{j}_{k}"

    def celda_a_geo(c):
        i, j, k = map(int, c.split("_"))
        return LAT0 + (i + 0.5) * TAM_CELDA, LON0 + (j + 0.5) * TAM_CELDA, k

    sur["celda"] = [celda3d(a, o, p) for a, o, p in zip(sur.latitude, sur.longitude, sur.depth)]

    def red_sismica(secuencia):
        # Mathematica: SimpleGraph[Graph[DirectedEdge @@@ Partition[secuencia, 2, 1]]]
        G = nx.Graph()
        G.add_nodes_from(set(secuencia))
        G.add_edges_from((a, b) for a, b in zip(secuencia[:-1], secuencia[1:]) if a != b)   # sin lazos ni aristas repetidas
        return G

    def componente_gigante(G):
        return G.subgraph(max(nx.connected_components(G), key=len)).copy()

    def medidas(G):
        Gg = componente_gigante(G)
        return dict(nodos=G.number_of_nodes(), enlaces=G.number_of_edges(), grado_medio=2 * G.number_of_edges() / G.number_of_nodes(),
                    componentes=nx.number_connected_components(G), C=nx.average_clustering(G), L=nx.average_shortest_path_length(Gg))

    G_real = red_sismica(sur.celda.tolist())
    m_real = medidas(G_real)
    mostrar(pd.Series(m_real).round(4))

# %% [markdown]
# > 📘 **A3 · Distancias entre sismos consecutivos.** Histograma de la distancia entre sismos consecutivos.
# >
# > 🔎 **Qué mirar:** Los sismos consecutivos suelen estar lejos entre sí (mediana de cientos de km): la actividad salta entre regiones. Esos saltos largos son los **atajos** que acortan los caminos de la red; el agrupamiento viene de las celdas que se repiten en secuencias cercanas.

# %% A3 · Distancias entre sismos consecutivos
if EJECUTAR_PARTE_A:
    # Distancia entre sismos consecutivos (Mathematica: distanciaArista + Histogram[..., "PDF", ScalingFunctions -> {None, "Log"}])
    def haversine(lat1, lon1, lat2, lon2):
        p1, p2 = np.radians(lat1), np.radians(lat2)
        a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
        return 6371 * 2 * np.arcsin(np.sqrt(a))

    d_consec = haversine(sur.latitude.values[:-1], sur.longitude.values[:-1], sur.latitude.values[1:], sur.longitude.values[1:])
    plt.hist(d_consec, bins=60, density=True, color="#c0392b", edgecolor="white", log=True)
    plt.xlabel("Distancia entre eventos consecutivos ΔD (km)"); plt.ylabel("Densidad (escala log)")
    plt.title("Los saltos largos entre sismos sucesivos son los atajos de la red"); plt.savefig(SALIDAS / "A3_distancias.png", dpi=150); ver()
    print(f"Mediana {np.median(d_consec):.0f} km · 90 % de los saltos < {np.percentile(d_consec, 90):.0f} km")

# %% [markdown]
# ## A4) ¿Es una red de mundo pequeño? Comparación con redes aleatorias (León et al., 2018)

# %% [markdown]
# > 📘 **A4 · Índice de mundo pequeño S.** Compara la red real con redes aleatorias (Erdős–Rényi) de igual tamaño, para cada tamaño de celda, y calcula S = (C/Cr) / (L/Lr).
# >
# > 🔎 **Qué mirar:** S > 1 en todas las escalas → red de **pequeño mundo**.

# %% A4 · Índice de mundo pequeño S
if EJECUTAR_PARTE_A:
    def nulo_aleatorio(G, nsim=30, seed=0):
        # Mathematica: RandomGraph[{VertexCount[g], EdgeCount[g]}]
        r = np.random.default_rng(seed); n, m = G.number_of_nodes(), G.number_of_edges()
        Cs, Ls = [], []
        for _ in range(nsim):
            R = nx.gnm_random_graph(n, m, seed=int(r.integers(1e9)))
            Cs.append(nx.average_clustering(R)); Ls.append(nx.average_shortest_path_length(componente_gigante(R)))
        return np.mean(Cs), np.mean(Ls)

    def indice_S(G, nsim=30, seed=0):
        m = medidas(G); Cr, Lr = nulo_aleatorio(G, nsim, seed)
        return dict(C=m["C"], Cr=Cr, L=m["L"], Lr=Lr, S=(m["C"] / Cr) / (m["L"] / Lr))

    NSIM = NSIM_NULOS
    filas = []
    for tam in TAMANOS_CELDA:
        TAM_CELDA = tam
        seq = [celda3d(a, o, p) for a, o, p in zip(sur.latitude, sur.longitude, sur.depth)]
        G = red_sismica(seq); r = indice_S(G, NSIM, seed=1)
        filas.append(dict(celda_km=round(tam * 111), nodos=G.number_of_nodes(), enlaces=G.number_of_edges(), **{k: round(v, 4) for k, v in r.items()}))
    TAM_CELDA = 0.25
    tabla_S = pd.DataFrame(filas); mostrar(tabla_S)

# %% [markdown]
# > 📘 **A4 · Gráfica de S.** Barras del índice S por tamaño de celda.
# >
# > 🔎 **Qué mirar:** S es mayor con celdas finas y siempre por encima de la línea S = 1.

# %% A4 · Gráfica de S
if EJECUTAR_PARTE_A:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(tabla_S.celda_km.astype(str) + " km", tabla_S.S, color="#8e44ad")
    ax.axhline(1, ls="--", c="k"); ax.set_ylabel("S = (C/Cr)/(L/Lr)")
    for i, v in enumerate(tabla_S.S): ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontweight="bold")
    ax.set_title("Índice de mundo pequeño S > 1 en todas las escalas"); plt.savefig(SALIDAS / "A4_indice_S.png", dpi=150); ver()

# %% [markdown]
# ## A5) Nodos centrales y comunidades

# %% [markdown]
# > 📘 **A5 · Centralidad y comunidades.** Calcula la intermediación de cada celda y detecta comunidades por modularidad. Dibuja el **mapa de la red** (tamaño = intermediación, color = comunidad).
# >
# > 🔎 **Qué mirar:** Qué celdas funcionan como puente entre regiones sísmicas y cuántas comunidades hay.

# %% A5 · Centralidad y comunidades
if EJECUTAR_PARTE_A:
    btw = nx.betweenness_centrality(G_real, normalized=True)
    com = nx.community.greedy_modularity_communities(G_real)
    mod = nx.community.modularity(G_real, com)
    id_com = {n: k for k, c in enumerate(com) for n in c}
    geo = {n: celda_a_geo(n) for n in G_real.nodes}

    fig, ax = plt.subplots(figsize=(9, 9))
    dibujar_geojson(ax, DATOS / "municipios_valle.geojson", color="none", borde="#2c3e50", lw=0.6, zorder=4)   # Valle del Cauca
    for a, b in G_real.edges:
        ax.plot([geo[a][1], geo[b][1]], [geo[a][0], geo[b][0]], c="#95a5a6", lw=0.3, alpha=0.4)
    nodos = list(G_real.nodes)
    ax.scatter([geo[n][1] for n in nodos], [geo[n][0] for n in nodos], s=[10 + 3000 * btw[n] for n in nodos],
               c=[id_com[n] % 20 for n in nodos], cmap="tab20", edgecolor="k", linewidth=0.3, zorder=3)
    ax.plot(-76.532, 3.452, marker="*", ms=20, color="red", mec="white", zorder=4, label="Cali")
    ax.set_aspect("equal"); ax.legend(loc="lower left")
    ax.set_title(f"Red sísmica 3D (celdas de 28 km): {len(com)} comunidades, modularidad {mod:.2f}\nTamaño = intermediación")
    plt.savefig(SALIDAS / "A5_red_comunidades.png", dpi=150); ver()
    top = sorted(btw, key=btw.get, reverse=True)[:8]
    mostrar(pd.DataFrame([dict(celda=n, lat=round(geo[n][0], 2), lon=round(geo[n][1], 2), bin_prof=geo[n][2], intermediacion=round(btw[n], 4)) for n in top]))

# %% [markdown]
# ## A6) Pregunta 1: caminata aleatoria frente a Poisson independiente
# Se ajustan los generadores con los sismos de **1977–2008** y se comparan con lo que **realmente** ocurrió en **2009–2021**, que el modelo no vio. También se incluye el **modelo nulo de la clase**: barajar los tiempos y conservar las celdas.

# %% [markdown]
# > 📘 **A6 · Generadores: caminata, Poisson y nulo de clase.** Separa 1977–2008 (ajuste) y 2009–2021 (prueba). Define tres generadores de catálogos sintéticos: **caminata aleatoria** sobre la red (cadena de Markov con las transiciones observadas), **Poisson independiente** y el **nulo de la clase** (tiempos barajados).
# >
# > 🔎 **Qué mirar:** Cuántos sismos hay en cada periodo.

# %% A6 · Generadores: caminata, Poisson y nulo de clase
if EJECUTAR_PARTE_A:
    CORTE = pd.Timestamp(CORTE_P1, tz="UTC")
    ent = sur[sur.time < CORTE].reset_index(drop=True); prueba = sur[sur.time >= CORTE].reset_index(drop=True)
    seq_ent, seq_pru = ent.celda.tolist(), prueba.celda.tolist()
    dt_ent = np.diff(ent.time.values).astype("timedelta64[s]").astype(float) / 86400   # días
    mismo_ent = np.array([a == b for a, b in zip(seq_ent[:-1], seq_ent[1:])])
    mags_por_celda = ent.groupby("celda").mag.apply(np.array).to_dict()
    print(f"Entrenamiento: {len(ent)} sismos · Prueba: {len(prueba)} sismos")

    # Matriz de transición P(j | i) = n_ij / sum_k n_ik
    trans = {}
    for a, b in zip(seq_ent[:-1], seq_ent[1:]):
        trans.setdefault(a, {}).setdefault(b, 0); trans[a][b] += 1
    celdas_ent, frec = np.unique(seq_ent, return_counts=True); pi = frec / frec.sum()

    def gen_caminata(n, r):
        c = r.choice(celdas_ent, p=pi); seq, dts, ms = [c], [], [r.choice(mags_por_celda[c])]
        for _ in range(n - 1):
            dest = trans.get(c)
            if not dest: c2 = r.choice(celdas_ent, p=pi)
            else: k = list(dest); w = np.array([dest[x] for x in k], float); c2 = k[r.choice(len(k), p=w / w.sum())]
            pool = dt_ent[mismo_ent] if c2 == c else dt_ent[~mismo_ent]          # tiempos según el tipo de paso
            dts.append(r.choice(pool)); ms.append(r.choice(mags_por_celda[c2])); seq.append(c2); c = c2
        return seq, np.array(dts), np.array(ms)

    def gen_poisson(n, r):
        seq = list(r.choice(celdas_ent, size=n, p=pi))
        dts = r.exponential(dt_ent.mean(), n - 1)
        ms = mc - 0.05 + r.exponential(np.log10(np.e) / b_aki(ent.mag.round(1), mc)[0], n)   # G-R continua
        ms = np.where(r.random(n) < (ent.mag < mc).mean(), r.choice(ent.mag[ent.mag < mc].values, n), ms)  # misma proporción bajo Mc
        return seq, dts, ms

    def gen_nulo_clase(n, r):
        # Mathematica: shuffledTimes = RandomSample[times]; nullSequence = SortBy[Transpose[{shuffledTimes, cells}], First]
        idx = r.choice(len(seq_ent), size=n, replace=False) if n <= len(seq_ent) else r.choice(len(seq_ent), size=n)
        return [seq_ent[i] for i in idx], r.choice(dt_ent, n - 1), ent.mag.values[idx]

# %% [markdown]
# > 📘 **A6 · Evaluación pregunta 1.** Genera `REPS_P1` catálogos con cada generador y los compara con 2009–2021 en S, coeficiente de variación de los tiempos, intermediación (Spearman), distribución de grados y de tiempos (KS) y *b*.
# >
# > 🔎 **Qué mirar:** La tabla: cuál generador queda más cerca de lo observado en cada métrica.

# %% A6 · Evaluación pregunta 1 (tarda ~1 min)
if EJECUTAR_PARTE_A:
    from scipy.stats import spearmanr, ks_2samp
    G_pru = red_sismica(seq_pru); btw_pru = nx.betweenness_centrality(G_pru)
    dt_pru = np.diff(prueba.time.values).astype("timedelta64[s]").astype(float) / 86400
    deg_pru = np.array([d for _, d in G_pru.degree()])

    def evaluar(seq, dts, ms, r):
        G = red_sismica(seq); m = medidas(G); Cr, Lr = nulo_aleatorio(G, 5, int(r.integers(1e9)))
        b_ = nx.betweenness_centrality(G); comun = [n for n in btw_pru if n in b_]
        rho = spearmanr([btw_pru[n] for n in comun], [b_[n] for n in comun]).correlation if len(comun) > 5 else np.nan
        return dict(C=m["C"], L=m["L"], S=(m["C"] / Cr) / (m["L"] / Lr), rho_intermediacion=rho,
                    KS_grado=ks_2samp(deg_pru, [d for _, d in G.degree()]).statistic,
                    CV_tiempos=np.std(dts) / np.mean(dts), KS_tiempos=ks_2samp(dt_pru, dts).statistic, b=b_aki(np.round(ms, 1), mc)[0])

    r = np.random.default_rng(7); n = len(seq_pru); REPS = REPS_P1
    res = []
    for nombre, gen in [("Caminata aleatoria (red)", gen_caminata), ("Poisson independiente", gen_poisson), ("Nulo de la clase (tiempos barajados)", gen_nulo_clase)]:
        t0 = time.time()
        for _ in range(REPS): res.append(dict(modelo=nombre, **evaluar(*gen(n, r), r)))
        print(f"{nombre}: {time.time() - t0:.1f} s")
    res = pd.DataFrame(res)
    Cr_o, Lr_o = nulo_aleatorio(G_pru, 10, 3); mo = medidas(G_pru)
    obs = dict(C=mo["C"], L=mo["L"], S=(mo["C"] / Cr_o) / (mo["L"] / Lr_o), rho_intermediacion=1.0, KS_grado=0.0,
               CV_tiempos=np.std(dt_pru) / np.mean(dt_pru), KS_tiempos=0.0, b=b_aki(prueba.mag.round(1), mc)[0])
    resumen_P1 = res.groupby("modelo").agg(["mean", "std"]).round(3)
    resumen_P1.loc[("Observado 2009–2021")] = [v for k in res.columns[1:] for v in (round(obs[k], 3), 0.0)]
    mostrar(resumen_P1)

# %% [markdown]
# > 📘 **A6 · Gráfica pregunta 1.** Cajas por métrica para los tres generadores, con la línea roja de lo observado.
# >
# > 🔎 **Qué mirar:** Cuál caja queda sobre la línea roja (o más abajo, en las métricas KS).

# %% A6 · Gráfica pregunta 1
if EJECUTAR_PARTE_A:
    metricas = [("S", "Índice de mundo pequeño S"), ("CV_tiempos", "CV de tiempos entre eventos"), ("rho_intermediacion", "ρ Spearman de intermediación"),
                ("KS_grado", "KS distribución de grado (↓ mejor)"), ("KS_tiempos", "KS tiempos entre eventos (↓ mejor)"), ("b", "Valor b")]
    cols = {"Caminata aleatoria (red)": "#8e44ad", "Poisson independiente": "#7f8c8d", "Nulo de la clase (tiempos barajados)": "#e67e22"}
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (k, t) in zip(axs.ravel(), metricas):
        data = [res[res.modelo == m][k].dropna().values for m in cols]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for p, c in zip(bp["boxes"], cols.values()): p.set_facecolor(c); p.set_alpha(0.75)
        if k not in ("KS_grado", "KS_tiempos", "rho_intermediacion"): ax.axhline(obs[k], c="#c0392b", lw=2.5, ls="--", label="Observado 2009–2021")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Caminata", "Poisson", "Nulo clase"]); ax.set_title(t)
    axs[0, 0].legend(fontsize=9)
    plt.suptitle("Pregunta 1: ¿qué generador reproduce mejor la sismicidad que no vio?", fontweight="bold", fontsize=14)
    plt.tight_layout(); plt.savefig(SALIDAS / "A6_pregunta1.png", dpi=150); ver()

# %% [markdown]
# > 📘 **A6 · ¿Quién gana?.** Declara el ganador de cada métrica, o un empate práctico si la ventaja es menor que una desviación estándar.
# >
# > 🔎 **Qué mirar:** El resultado de la pregunta 1 es mixto: la caminata queda más cerca del S y del CV de tiempos observados, pero con **empate práctico** (la variabilidad entre réplicas es grande); el nulo de la clase gana con claridad solo en la distribución de grados.

# %% A6 · ¿Quién gana?
if EJECUTAR_PARTE_A:
    def gana(k, menor_mejor=False, objetivo=None):
        m, s = res.groupby("modelo")[k].mean(), res.groupby("modelo")[k].std()
        err = (m - objetivo).abs() if objetivo is not None else (m if menor_mejor else -m)
        o = err.sort_values(); mejor, segundo = o.index[0], o.index[1]
        claro = (o.iloc[1] - o.iloc[0]) > max(s[mejor], s[segundo])          # ventaja mayor que una desviación estándar
        return f"{mejor}" + ("" if claro else f"  (empate práctico con {segundo})")
    print("Más cercano al S observado:          ", gana("S", objetivo=obs["S"]))
    print("Más cercano al CV de tiempos real:   ", gana("CV_tiempos", objetivo=obs["CV_tiempos"]))
    print("Mejor intermediación (ρ más alto):   ", gana("rho_intermediacion"))
    print("Mejor distribución de grado (KS ↓):  ", gana("KS_grado", menor_mejor=True))
    print("Mejores tiempos entre eventos (KS ↓):", gana("KS_tiempos", menor_mejor=True))
    print("Más cercano al b observado:          ", gana("b", objetivo=obs["b"]))

# %% [markdown]
# ## G) Caminata aleatoria → SNN entrenada → riesgo por microzona
# La caminata sobre la red sísmica produce una secuencia de sismos (celda, magnitud). Cada sismo se pasa por la SNN **ya entrenada**
# y se promedia la probabilidad de riesgo Alto o Muy alto en cada microzona. Se compara con el generador de Poisson independiente.
# Solo se usan sismos dentro del rango con que se entrenó la SNN (M, profundidad y distancia).

# %% [markdown]
# > 📘 **G · Generar sismos con la caminata y evaluarlos con la SNN.** La caminata y Poisson generan 30 000 sismos cada uno. Se toman los que caen en el rango de entrenamiento y la SNN **ya entrenada** calcula P(Alto o Muy alto) en cada microzona. No se reentrena nada.
# >
# > 🔎 **Qué mirar:** Cuántos sismos entran al rango y la tabla de riesgo medio por zona con cada generador.

# %% G · Generar sismos con la caminata y evaluarlos con la SNN
if EJECUTAR_PARTE_A:
    N_PASOS = 30000                  # sismos que produce cada generador
    PISOS_G = 5                      # edificio de referencia
    PROF_REP = {2: 65.0, 3: 150.0}   # profundidad representativa de las celdas de 30–100 km y de más de 100 km
    r_g = np.random.default_rng(SEMILLA + 7)

    def evaluar_generador(seq, ms):
        """Pasa cada sismo simulado por la SNN entrenada: devuelve P(Alto o Muy alto) por sismo y microzona, y los sismos usados."""
        geo = [celda_a_geo(c) for c in seq]
        ev = pd.DataFrame({"lat": [g[0] for g in geo], "lon": [g[1] for g in geo], "k": [g[2] for g in geo], "M": np.asarray(ms, float)})
        ev = ev[ev.k.isin(PROF_REP) & ev.M.between(esc.M.min(), esc.M.max())].copy()
        ev["prof"] = ev.k.map(PROF_REP)
        filas = []
        for z, r_ in ZONAS.iterrows():
            zl, zo = CENTRO.loc[z]
            d = pd.DataFrame(dict(zona=z, M=ev.M.values, prof_km=ev.prof.values, repi_km=haversine(ev.lat.values, ev.lon.values, zl, zo),
                                  azimut=np.degrees(np.arctan2(ev.lon.values - zo, ev.lat.values - zl)) % 360, pisos=PISOS_G, Tb_s=0.1 * PISOS_G))
            for col, v in r_.items(): d[col] = v
            filas.append(d)
        d = pd.concat(filas, ignore_index=True)
        d = d[d.repi_km.between(esc.repi_km.min(), esc.repi_km.max())].reset_index(drop=True)
        Xz = (matriz_X(d).values - mu) / sd
        d["p_alto"] = np.mean([m.predict_proba(Xz)[:, 2:].sum(1) for m in snns], axis=0)
        return d, ev

    seq_w, _, ms_w = gen_caminata(N_PASOS, r_g)
    seq_p, _, ms_p = gen_poisson(N_PASOS, r_g)
    res_G = {"Caminata aleatoria": evaluar_generador(seq_w, ms_w), "Poisson independiente": evaluar_generador(seq_p, ms_p)}
    tabla_G = pd.DataFrame({n: d.groupby("zona").p_alto.mean() * 100 for n, (d, ev) in res_G.items()})
    tabla_G = tabla_G.loc[tabla_G.mean(1).sort_values(ascending=False).index].round(1)
    print("Sismos intraplaca con M en el rango de la SNN, antes de filtrar por distancia a Cali (de", N_PASOS, "generados):", {n: len(ev) for n, (d, ev) in res_G.items()})
    print("Probabilidad media (%) de riesgo Alto o Muy alto por microzona, dado un sismo simulado del generador (edificio de", PISOS_G, "pisos):")
    mostrar(tabla_G)
    tabla_G.to_csv(SALIDAS / "G_riesgo_por_generador.csv")

# %% [markdown]
# > 📘 **G · Gráfica: sismos simulados y riesgo por microzona.** Barras del riesgo medio por zona con cada generador y **mapa** de los epicentros generados por la caminata.
# >
# > 🔎 **Qué mirar:** Mismo orden de zonas con los dos generadores; la caminata da valores algo más altos.

# %% G · Gráfica: sismos simulados y riesgo por microzona
if EJECUTAR_PARTE_A:
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
    tabla_G.rename(index=NOMBRE).plot.barh(ax=axs[0], color=["#c0392b", "#7f8c8d"]); axs[0].invert_yaxis()
    axs[0].set_xlabel("P(Alto o Muy alto) media, %"); axs[0].set_title("La SNN evalúa los sismos de cada generador")
    ev_w = res_G["Caminata aleatoria"][1]
    dibujar_geojson(axs[1], DATOS / "municipios_valle.geojson", color="#f2f3f4", borde="#b3bfc4", lw=0.4)
    sc = axs[1].scatter(ev_w.lon, ev_w.lat, c=ev_w.M, s=14 + 30 * (ev_w.M - ev_w.M.min()), cmap="YlOrRd", alpha=0.7, edgecolor="k", linewidth=0.3)
    axs[1].scatter([-76.532], [3.4516], marker="*", s=300, c="#2980b9", edgecolor="k", label="Cali"); axs[1].legend(loc="upper right")
    plt.colorbar(sc, ax=axs[1], label="Magnitud"); axs[1].set_xlabel("Longitud"); axs[1].set_ylabel("Latitud")
    axs[1].set_title("Epicentros generados por la caminata aleatoria (celdas de 28 km)"); axs[1].set_aspect("equal")
    plt.tight_layout(); plt.savefig(SALIDAS / "G_caminata_snn.png", dpi=150); ver()

# %% [markdown]
# ## C) Contraste con la red de acelerógrafos del SGC (80 estaciones)
# PGA registrada en el sismo SGC2026pqqmro frente a las GMPE intraplaca del generador de escenarios.
# Requiere `openquake.engine`; si no está instalado, el chunk se salta.

# %% [markdown]
# > 📘 **C · PGA del SGC frente a BC Hydro 2016 y Zhao 2006.** Compara la aceleración registrada en 80 estaciones del SGC con las GMPE intraplaca (BC Hydro 2016 y Zhao 2006). Calcula el término de evento y los residuos de Cali. Solo corre si `openquake.engine` está instalado.
# >
# > 🔎 **Qué mirar:** Si no está OpenQuake, verás el aviso y se salta.

# %% C · PGA del SGC frente a BC Hydro 2016 y Zhao 2006
sgc = pd.read_csv(DATOS / "sgc_aceleraciones_SGC2026pqqmro.csv")
evento_sgc = json.load(open(DATOS / "sgc_evento_SGC2026pqqmro.json", encoding="utf-8"))
M_EV, H_EV = evento_sgc["origen"]["magnitud"], evento_sgc["origen"]["profundidad_km"]
try:
    from openquake.hazardlib.gsim.abrahamson_2015 import AbrahamsonEtAl2015SSlab
    from openquake.hazardlib.gsim.zhao_2006 import ZhaoEtAl2006SSlab
    from openquake.hazardlib.contexts import simple_cmaker
    def gmpe_pga(rhip):
        cm = simple_cmaker([AbrahamsonEtAl2015SSlab(), ZhaoEtAl2006SSlab()], ["PGA"])
        c = cm.new_ctx(len(rhip)); c.mag = M_EV; c.hypo_depth = H_EV; c.rhypo = rhip; c.rrup = rhip
        c.vs30 = 760.0; c.backarc = False; c.sids = np.arange(len(rhip))
        mean, sig, tau, phi = cm.get_mean_stds([c]); return mean[:, 0, :].mean(0)
    sgc["resid_ln"] = np.log(sgc.pga_h_geomean_g) - gmpe_pga(sgc.dist_hip_km.values.astype(float))
    est["dist_hip_km"] = np.sqrt(haversine(4.99, -76.29, est.lat.values, est.lon.values) ** 2 + H_EV ** 2)
    est["resid_ln"] = np.log(np.sqrt(est.PGA_EW_g * est.PGA_NS_g)) - gmpe_pga(est.dist_hip_km.values)
    TERMINO_EVENTO = sgc[sgc.dist_hip_km <= 300].resid_ln.mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(sgc.dist_hip_km, sgc.resid_ln, c="#7f8c8d", label="Red SGC")
    ax.scatter(est.dist_hip_km, est.resid_ln, marker="*", s=220, c="#c0392b", label="Cali (Informe #1)")
    ax.axhline(0, c="k"); ax.axhline(TERMINO_EVENTO, c="#2980b9", ls="--", label=f"Término de evento ≤300 km = {TERMINO_EVENTO:+.2f}")
    ax.set_xscale("log"); ax.set_xlabel("Distancia hipocentral (km)"); ax.set_ylabel("ln(obs / mediana GMPE)"); ax.legend()
    ax.set_title("Residuos de PGA: red SGC por debajo de la GMPE; Cali por encima")
    plt.tight_layout(); plt.savefig(SALIDAS / "C_residuos_sgc.png", dpi=150); ver()
    mostrar(est.set_index("estacion")[["zona", "resid_ln"]].assign(resid_corregido=lambda d: d.resid_ln - TERMINO_EVENTO).round(2))
except ImportError:
    TERMINO_EVENTO = None
    print("openquake no está instalado: se omite el contraste con las GMPE (pip install openquake.engine).")


# %% [markdown]
# ## D) Simulador de escenarios
# Corre los escenarios del chunk P con el ensamble de SNN. Para agregar uno, edita `ESCENARIOS_SIM` y vuelve a correr este chunk.

# %% [markdown]
# > 📘 **D · Simular escenarios.** Evalúa con la SNN cada escenario de `ESCENARIOS_SIM` y avisa si alguno extrapola.
# >
# > 🔎 **Qué mirar:** El mapa de calor escenario × zona. Para agregar uno, edita `ESCENARIOS_SIM` en P y vuelve a correr D y E.

# %% D · Simular escenarios
simulaciones = []
RANGO = dict(M=(esc.M.min(), esc.M.max()), prof_km=(esc.prof_km.min(), esc.prof_km.max()), repi_km=(esc.repi_km.min(), esc.repi_km.max()))
for nombre, M_, la, lo, h, p in ESCENARIOS_SIM:
    d_min = min(haversine(la, lo, *CENTRO.loc[z]) for z in CENTRO.index)
    fuera = [k for k, v in dict(M=M_, prof_km=h, repi_km=d_min).items() if not (RANGO[k][0] <= v <= RANGO[k][1])]
    if fuera: print(f"⚠ «{nombre}»: {', '.join(fuera)} fuera del rango de entrenamiento → la red extrapola; tomar con cautela.")
    t = escenario(M_, la, lo, h, pisos=p)
    simulaciones.append(dict(nombre=nombre, M=M_, lat=la, lon=lo, prof_km=h, pisos=p,
                             zonas=[dict(zona=z, nombre_zona=NOMBRE[z], **{c: float(t.loc[z, c]) for c in CLASES},
                                         p_alto=float(t.loc[z, "P(Alto o Muy alto)"]), clase=t.loc[z, "clase"]) for z in t.index]))
tabla_sim = pd.DataFrame([dict(escenario=s["nombre"], zona=z["zona"], p_alto=z["p_alto"]) for s in simulaciones for z in s["zonas"]])
piv = tabla_sim.pivot(index="zona", columns="escenario", values="p_alto").loc[Pz.index, [s_["nombre"] for s_ in simulaciones]]
fig, ax = plt.subplots(figsize=(13, 4.8))
im = ax.imshow(piv.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): ax.text(j, i, f"{100 * piv.values[i, j]:.0f} %", ha="center", va="center", color="white" if piv.values[i, j] > 0.55 else "black")
ax.set_yticks(range(len(piv))); ax.set_yticklabels([f"{z} · {NOMBRE[z]}" for z in piv.index])
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([textwrap.fill(c, 20) for c in piv.columns], fontsize=8.5); ax.grid(False)
ax.set_title("Simulaciones: P(riesgo Alto o Muy alto) por microzona"); fig.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout(); plt.savefig(SALIDAS / "D_simulaciones.png", dpi=150); ver()
mostrar(piv.round(2))


# %% [markdown]
# ## E) Exportación para el visor del Laboratorio TerrarIA
# - `salidas/zonificacion_cali.geojson`: un punto por microzona (ubicación de sus estaciones) con P(Alto o Muy alto) por rango de magnitud, clase observada en 2026 y registros.
# - `salidas/simulaciones_cali.json`: resultado de cada escenario del chunk D.
# - `salidas/red_sismica.geojson`: nodos (celdas 3D) y aristas de la red de mundo pequeño.
# - `salidas/zonificacion-data.js`: lo mismo en una variable global `ZONIFICACION_CALI`, para abrir con doble clic (patrón `datos.js` del laboratorio).

# %% [markdown]
# > 📘 **E · Exportar GeoJSON, JSON y data.js.** Escribe los archivos para el visor del laboratorio: `zonificacion_cali.geojson`, `simulaciones_cali.json`, `red_sismica.geojson` y `zonificacion-data.js`.
# >
# > 🔎 **Qué mirar:** Los tamaños de los archivos en `salidas/`.

# %% E · Exportar GeoJSON, JSON y data.js
def _limpio(v):
    if isinstance(v, (np.floating, float)): return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)): return int(v)
    return v

feats = []
for z in Pz.index:
    la, lo = CENTRO.loc[z]; zi = ZONAS.loc[z]; e_ = est[est.zona == z]
    props = dict(zona=z, nombre=NOMBRE[z], T0_min=_limpio(zi.T0_min), T0_max=_limpio(zi.T0_max),
                 esp_terciario_m=_limpio(zi.esp_terciario_m), esp_basamento_m=_limpio(zi.esp_basamento_m),
                 estaciones=", ".join(e_.estacion), pga_2026_g=_limpio(e_.PGA_g.max()),
                 clase_observada_2026=obs_2026.get(z), p_alto_escenario_2026=_limpio(e2026.loc[z, "P(Alto o Muy alto)"]))
    for mb in Pz.columns: props["p_alto_M" + str(mb).replace(",", ".").replace("–", "_")] = _limpio(Pz.loc[z, mb])
    feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(lo, 6), round(la, 6)]), properties=props))
zonif = dict(type="FeatureCollection", name="zonificacion_cali_snn", features=feats,
             metadata=dict(modelo=f"SNN ensamble {len(snns)} semillas, ancho {SNN_ANCHO}, profundidad {SNN_PROFUNDIDAD}",
                           edificios="4 a 7 pisos", advertencia="Ejercicio académico con escenarios simulados; puntos = ubicación de estaciones, no polígonos de microzona."))
json.dump(zonif, open(SALIDAS / "zonificacion_cali.geojson", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(simulaciones, open(SALIDAS / "simulaciones_cali.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

red_feats = []
if EJECUTAR_PARTE_A:
    for n in G_real.nodes:
        la, lo, k = geo[n]
        red_feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(lo, 4), round(la, 4)]),
                              properties=dict(celda=n, bin_profundidad=k, intermediacion=round(btw[n], 5), comunidad=int(id_com[n]), grado=G_real.degree(n))))
    for a, b in G_real.edges:
        red_feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=[[round(geo[a][1], 4), round(geo[a][0], 4)], [round(geo[b][1], 4), round(geo[b][0], 4)]]),
                              properties=dict(origen=a, destino=b)))
red_geo = dict(type="FeatureCollection", name="red_sismica_mundo_pequeno", features=red_feats)
json.dump(red_geo, open(SALIDAS / "red_sismica.geojson", "w", encoding="utf-8"), ensure_ascii=False)

paquete = dict(generado=time.strftime("%Y-%m-%d %H:%M"), zonificacion=zonif, simulaciones=simulaciones, red_sismica=red_geo,
               indice_S=tabla_S.to_dict("records") if EJECUTAR_PARTE_A else None,
               metricas_P2=json.loads(resumen_P2.round(4).to_json()))
with open(SALIDAS / "zonificacion-data.js", "w", encoding="utf-8") as f:
    f.write("// Generado por zonificacion_cali.py. Cargar con <script src> antes del JS del visor.\n")
    f.write("window.ZONIFICACION_CALI = " + json.dumps(paquete, ensure_ascii=False) + ";\n")
for p in ["zonificacion_cali.geojson", "simulaciones_cali.json", "red_sismica.geojson", "zonificacion-data.js"]:
    print(f"{p:28s} {(SALIDAS / p).stat().st_size / 1024:8.1f} KB")


# %% [markdown]
# ## F) Resumen de resultados y artefactos

# %% [markdown]
# > 📘 **F · Resumen y artefactos.** Imprime las respuestas a las preguntas 1 y 2 y guarda los pesos de la SNN, la estandarización y las tablas de resultados.
# >
# > 🔎 **Qué mirar:** El resumen final para copiar al informe.

# %% F · Resumen y artefactos
s_snn, s_rf = resumen_P2.loc["SNN"], resumen_P2.loc["Bosque aleatorio"]
if EJECUTAR_PARTE_A:
  print("PREGUNTA 1 · Generadores de sismos (evaluados con datos no vistos)")
  for k in ["S", "CV_tiempos", "rho_intermediacion", "KS_grado", "KS_tiempos", "b"]:
    print(f"  {k:20s} observado {obs[k]:7.3f} | " + " | ".join(f"{m.split(' (')[0]} {res[res.modelo == m][k].mean():7.3f}" for m in cols))
print(f"\nPREGUNTA 2 · SNN frente a bosque aleatorio (prueba, {len(SEMILLAS_SNN)} semilla(s))")
for k in ["F1_Alto", "F1_Muy_alto", "F1_Alto_y_Muy_alto", "F1_macro", "Brier_alto"]:
    pm = lambda r: f"{r[(k, 'mean')]:.3f}" + (f" ± {r[(k, 'std')]:.3f}" if pd.notna(r[(k, 'std')]) else "")   # sin ± si hay una sola semilla
    print(f"  {k:20s} SNN {pm(s_snn)} | RF {pm(s_rf)}")
print(f"  Diferencia F1(Alto, Muy alto) SNN − RF: {np.mean(dif):+.3f}  (IC 95 % [{li:+.3f}, {ls_:+.3f}])")

np.savez(SALIDAS / "snn_pesos_semilla1.npz", *snns[0].W, *snns[0].b)
json.dump(dict(mu=mu.tolist(), sd=sd.tolist(), variables=list(X_df.columns), clases=CLASES), open(SALIDAS / "snn_estandarizacion.json", "w"), indent=1)
resumen_P2.to_csv(SALIDAS / "resultados_pregunta2.csv")
if EJECUTAR_PARTE_A: resumen_P1.to_csv(SALIDAS / "resultados_pregunta1.csv"); tabla_S.to_csv(SALIDAS / "indice_S.csv", index=False)
print("\nArtefactos en:", SALIDAS.resolve())
