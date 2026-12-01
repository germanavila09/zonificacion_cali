## Piloto web e informe técnico

- [Portal del proyecto](https://477154ff.modelo-zonificacion-cali.pages.dev/)
- [Visor y laboratorio interactivo](https://477154ff.modelo-zonificacion-cali.pages.dev/laboratorio)
- [Simulación paso a paso](https://477154ff.modelo-zonificacion-cali.pages.dev/simulacion_paso_a_paso)
- [Informe técnico integral (PDF)](Informe_tecnico_integral_sismicidad_Cali_German_Avila.pdf)

Proyecto académico experimental. No sustituye evaluaciones oficiales de amenaza o riesgo sísmico. El entrenamiento de modelos requiere ejecución local; el piloto utiliza inferencia en el navegador. El registro operativo de edificaciones colapsadas no se redistribuye en esta copia pública.

# Modelo de zonificación sísmica de Cali (SNN + redes complejas)

Paquete para correr el modelo **localmente en VS Code** por chunks (`# %%`), ajustarlo poco a poco y exportar resultados que el **visor del Laboratorio TerrarIA** pueda mostrar (simulaciones y zonificación).

Curso: Fundamentos de Computación Inteligente, Doctorado en Ingeniería, Universidad del Valle. Autor: Germán Ávila Rodríguez.

## Contenido

```
modelo_zonificacion_cali/
├── zonificacion_cali.py      ← el modelo, en chunks "# %%" (ventana interactiva de VS Code)
├── zonificacion_cali.ipynb   ← el mismo modelo como notebook, ya ejecutado, con una explicación antes de cada chunk
├── environment.yml           ← entorno conda
├── entrenar_local.py         ← entrena la SNN con tus parámetros y la exporta al visor
├── servir_visor.py           ← sirve los visores por HTTP y permite entrenar desde el navegador
├── snn_nucleo.py             ← la red y las métricas, como módulo
├── visor/                    ← visor GeoRiesgo paso a paso (HTML + datos)
├── Guia_conceptos.md         ← guía de estudio: cada chunk explicado, con resultados y figuras
├── generar_escenarios.py     ← (opcional) regenera el dataset de escenarios con OpenQuake
├── requirements.txt
├── datos/                    ← el dataset
│   ├── escenarios_cali_entrenamiento.csv   60 000 filas = 10 000 sismos simulados × 6 microzonas
│   ├── catalogo-usgs-20210119.csv          catálogo USGS de la clase (9 009 sismos, 1900–2021)
│   ├── estaciones_cali_2026.csv            7 estaciones de Cali, sismo 10-ago-2026 (Informe #1 Univalle–OSSO)
│   ├── sgc_aceleraciones_SGC2026pqqmro.csv 80 estaciones de la red nacional de acelerógrafos (SGC)
│   ├── sgc_evento_SGC2026pqqmro.json       origen, tensores momento y enlaces a productos SGC
│   ├── comunas_cali.geojson                comunas de Cali (IDESC)
│   ├── municipios_valle.geojson            municipios del Valle
│   └── edificios_colapsados_cali.json      registro de colapsos (Observatorio GeoRiesgo)
└── salidas/                  ← se regenera en cada corrida
```

## Instalación

### Con conda (recomendado)

```bash
conda env create -f environment.yml
conda activate zonificacion-cali
```

En VS Code: instalar las extensiones **Python** y **Jupyter**, luego `Ctrl+Shift+P` → **Python: Select Interpreter** → `zonificacion-cali`. Al abrir el `.ipynb`, elegir el kernel `zonificacion-cali` en la esquina superior derecha.

Para el chunk C (contraste con el SGC) hace falta OpenQuake: con el entorno activo, `pip install openquake.engine`. Sin él, el chunk se salta solo.

Si se cambian dependencias: `conda env update -f environment.yml --prune`.

### Sin conda

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Cómo correrlo

- **Como notebook:** abre `zonificacion_cali.ipynb`, elige el kernel `zonificacion-cali` y corre celda por celda (o «Run All»). La **primera celda instala sola las librerías que falten** en el kernel activo (conda, venv o global) y las rutas de datos se buscan automáticamente (si no las encuentra, se asigna `RUTA_DATOS` en la celda P). Probado en Python 3.14 desde cero.
- **Por chunks:** abre `zonificacion_cali.py`, ubícate en un bloque `# %%` y pulsa **Shift+Enter** («Run Cell»). Las variables quedan en memoria en la ventana interactiva, así que puedes cambiar un parámetro y volver a correr solo lo que depende de él.
- **De punta a punta:** `python zonificacion_cali.py` tarda unos 3 minutos y deja figuras y archivos en `salidas/`.

### Orden del recorrido (7 pasos)

1. **Datos y EDA** (B1–B2, EDA 1–5): sin entrenamiento.
2. **Entrenar la SNN** (B3–B4).
3. **Entrenar el bosque aleatorio** (B5).
4. **Comparar** los dos modelos en Alto y Muy alto (B6, pregunta 2).
5. **Mapa de probabilidad** por microzona (B7).
6. **Red sísmica de pequeño mundo** y generadores de sismos (A1–A6, pregunta 1): se simula, no se entrena.
7. **Caminata aleatoria → SNN entrenada** (G): la caminata genera sismos y la SNN, tal como quedó, los evalúa. No se reentrena.

`MODO_RAPIDO = True` en el chunk P deja todo el recorrido en ≈ 1 minuto (1 SNN de 12 épocas, 1 bosque, menos redes aleatorias).

### Mapa de chunks

| Chunk | Qué hace | Tiempo |
|---|---|---|
| **P** | Parámetros: lo que normalmente se ajusta | — |
| **A1–A6** | Catálogo, Gutenberg-Richter, red sísmica 3D, índice de mundo pequeño S, centralidad y **pregunta 1** (caminata aleatoria vs. Poisson vs. nulo de clase) | ≈ 1,5 min |
| **B1–B2** | Registros de Cali 2026 y dataset de escenarios | segundos |
| **EDA 1–5** | EDA corto antes de entrenar: calidad, distribuciones, balance de clases, relaciones con la demanda y alertas (redundancias, fuga de información, extrapolación) | segundos |
| **B3** | Red auto-normalizada en NumPy: SELU, AlphaDropout, retropropagación y verificación del gradiente | segundos |
| **B4–B6** | Entrenamiento de la SNN (3 semillas), bosque aleatorio y **pregunta 2** (F1 de Alto y Muy alto, bootstrap, calibración) | ≈ 1 min |
| **B7** | Zonificación probabilística y escenario tipo 2026 | segundos |
| **G** | **Caminata aleatoria → SNN entrenada**: 30 000 sismos de la caminata y de Poisson, evaluados por la SNN; P(Alto o Muy alto) media por microzona | segundos |
| **C** | Contraste con las 80 estaciones del SGC; requiere `openquake.engine`, si no está se salta | segundos |
| **D** | **Simulador de escenarios**: edita `ESCENARIOS_SIM` en P y vuelve a correr D y E | segundos |
| **E** | **Exportación para el visor** | segundos |
| **F** | Resumen y artefactos (pesos de la red, estandarización, métricas) | — |

### Ajustes típicos (chunk P)

| Parámetro | Efecto |
|---|---|
| `MODO_RAPIDO = True` | Corrida de demostración en ≈ 1 minuto |
| `EJECUTAR_PARTE_A = False` | Salta la red sísmica y la caminata (G); útil mientras ajustas la SNN |
| `SNN_ANCHO`, `SNN_PROFUNDIDAD`, `SNN_DROPOUT` | Arquitectura; por defecto 50, 8 y 0,01, como `SNNnet[0.01, 50, 8]` de la clase |
| `SNN_EPOCAS`, `SNN_LR`, `SNN_PACIENCIA`, `SEMILLAS_SNN`, `SEMILLAS_RF` | Entrenamiento |
| `TAMANOS_CELDA`, `NSIM_NULOS`, `REPS_P1`, `CORTE_P1` | Red sísmica y pregunta 1 |
| `ESCENARIOS_SIM` | Sismos a simular: (nombre, M, lat, lon, profundidad, pisos) |

## Archivos para el visor del laboratorio (`salidas/`)

| Archivo | Contenido | Uso sugerido |
|---|---|---|
| `zonificacion_cali.geojson` | Un **punto por microzona** (ubicación de sus estaciones) con `p_alto_M5.5_6.0` … `p_alto_M7.5_7.9`, `p_alto_escenario_2026`, `clase_observada_2026`, T₀ y espesores | Capa de símbolos graduados o círculos proporcionales sobre las comunas |
| `simulaciones_cali.json` | Para cada escenario de `ESCENARIOS_SIM`: P(Bajo … Muy alto), P(Alto o Muy alto) y clase por zona | Selector de escenario en el visor |
| `red_sismica.geojson` | Nodos (celdas 3D con intermediación, comunidad y grado) y aristas de la red de mundo pequeño | Capa de red sísmica regional |
| `zonificacion-data.js` | Todo lo anterior en `window.ZONIFICACION_CALI` | Abrir el visor con doble clic, como `datos.js` de GeoRiesgo |

Integración en el visor de GeoRiesgo (`observatorios/georiesgo/frontend/index.html`):

```html
<script src="../modelo_zonificacion_cali/salidas/zonificacion-data.js"></script>
<script>
  const Z = window.ZONIFICACION_CALI;
  L.geoJSON(Z.zonificacion, {
    pointToLayer: (f, ll) => L.circleMarker(ll, {radius: 6 + 24 * f.properties.p_alto_escenario_2026,
                                                 color: '#922b21', fillOpacity: 0.7})
  }).bindPopup(l => `${l.feature.properties.zona} · ${l.feature.properties.nombre}<br>
                     P(Alto o Muy alto) M7,0–7,5: ${(100 * l.feature.properties['p_alto_M7.0_7.5']).toFixed(0)} %`).addTo(mapa);
</script>
```

## Visor de simulación y entrenamiento local

**Abrirlo por HTTP (recomendado):**

```bash
python servir_visor.py          # abre http://127.0.0.1:8765/laboratorio.html
```

Sirve los dos visores en tu equipo (solo en 127.0.0.1, puerto 8765; no choca con el Nginx del laboratorio en el 80) y activa el botón **Entrenar…** del laboratorio: eliges arquitectura, épocas, lote, tasa de aprendizaje, paciencia, redes del ensamble y bosque de referencia, y el modelo nuevo queda activo al terminar. Ctrl+C lo detiene. Solo usa la biblioteca estándar de Python.

- `visor/laboratorio.html`: tablero de una pantalla. Controles fijos a la izquierda y, a la vista, la **vista 3D** (hipocentro a su profundidad, sismicidad del catálogo bajo el Valle, rayo hasta Cali; exageración vertical ajustable), el mapa regional, el riesgo por barrio y los resultados en pestañas (clases por zona, barrido de magnitud, barrios, escenarios guardados). El modo **Caminata** genera los sismos en el navegador (número de pasos de 500 a 50 000 y semilla ajustables), los recorre en 3D y en el mapa, y evalúa cada uno con el modelo activo.
- `visor/simulacion_paso_a_paso.html`: el recorrido explicado en 7 pasos.

`visor/simulacion_paso_a_paso.html` es el visor GeoRiesgo del modelo en 7 pasos (datos, entrenamiento, comparación, laboratorio de escenarios, red sísmica y caminata aleatoria). Se abre con doble clic; necesita a su lado `simulacion-data.js` y `modelos-locales.js`, y conexión a internet para la librería de gráficos (D3).

**Laboratorio de escenarios (paso 5).** Magnitud, profundidad, pisos, umbral de alerta y epicentro (tocando el mapa). La red calcula en el navegador la probabilidad de riesgo Alto o Muy alto en las 6 microzonas y en los 362 barrios de Cali. Cada barrio toma el suelo de la microzona más cercana: es una aproximación, no la microzonificación oficial. Capas: barrios, comunas, estaciones, municipios del Valle y contornos MMI del 10-ago-2026. Los escenarios se guardan para compararlos, también entre modelos.

**Entrenar modelos en tu equipo:**

```bash
python entrenar_local.py                                   # parámetros del notebook (50 × 8, 3 semillas)
python entrenar_local.py --nombre ancha --ancho 100 --capas 4 --bosque
python entrenar_local.py --nombre rapida --epocas 10 --semillas 1
python entrenar_local.py --nombre prueba --escenarios mis_escenarios.csv   # columnas: nombre,M,lat,lon,prof,pisos
```

| Parámetro | Por defecto | Qué cambia |
|---|---|---|
| `--ancho`, `--capas`, `--dropout` | 50, 8, 0,01 | Arquitectura de la SNN |
| `--epocas`, `--lote`, `--lr`, `--paciencia` | 40, 512, 0,001, 8 | Entrenamiento |
| `--semillas` | 1 2 3 | Redes del ensamble |
| `--datos` | `datos/escenarios_cali_entrenamiento.csv` | Otro dataset (por ejemplo, regenerado con `generar_escenarios.py`) |
| `--bosque` | — | Entrena también el bosque aleatorio para comparar |

Cada modelo queda en `visor/modelos-locales.js` (recarga el visor y elígelo en «Modelo activo») y en `visor/modelos/<nombre>.json` (para «Cargar modelo» en la versión publicada). El visor compara sus métricas de prueba con las del notebook y verifica que el navegador reproduzca a Python. El código de la red está en `snn_nucleo.py`.

Para regenerar los datos del visor tras cambiar el notebook: `python visor/exportar_visor.py . visor/simulacion-data.js` , luego `python visor/agregar_capas.py visor/simulacion-data.js <barrios_cali.geojson> <contornos_mmi.geojson>` y `python visor/agregar_generador.py visor/simulacion-data.js datos/catalogo-usgs-20210119.csv` (transiciones de la red para generar la caminata en el navegador).

## Regenerar el dataset (opcional)

```bash
pip install openquake.engine       # Python 3.10–3.12
python generar_escenarios.py --salida . --n 10000 --b 0.92 --semilla 2026
```

Sobrescribe `datos/escenarios_cali_entrenamiento.csv`. Usa las GMPE intraplaca BC Hydro 2016 y Zhao 2006, y la amplificación por microzona calibrada con los registros de 2026.

**Ajustes pendientes:**
- **b de Gutenberg-Richter:** cambiar el 0,92 nacional del artículo por el b local, que el chunk A2 estima en 0,84 para lat < 6,2°.
- **Término de evento:** incluir el que el chunk C calcula con las estaciones del SGC (≈ −0,90).

## Limitaciones

- **Datos simulados:** el entrenamiento usa escenarios simulados, y la amplificación del suelo se calibró con un solo sismo (10-ago-2026). Repetir ese evento es circular.
- **Espectro provisional:** el espectro de referencia es el NSR-10 para suelo tipo B; hay que reemplazarlo por los espectros de la microzonificación de Cali.
- **Puntos, no polígonos:** las microzonas se representan con la ubicación de sus estaciones. El mapa por polígonos requiere el shapefile de la microzonificación 2005, y solo hay datos para 6 de las 10 zonas.
- **Extrapolación:** cuando un escenario tiene magnitud, profundidad o distancia fuera del rango de entrenamiento, el chunk D muestra una advertencia.
- **Alcance:** es un ejercicio académico y no sustituye la microzonificación oficial ni la NSR-10.


