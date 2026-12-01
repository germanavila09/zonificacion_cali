# Guía de conceptos · Zonificación sísmica de Cali (SNN + redes complejas)

Guía de estudio del notebook `zonificacion_cali.ipynb`, chunk por chunk: qué hace cada uno, qué conceptos usa, qué resultado da y qué figura produce.

**Curso:** Fundamentos de Computación Inteligente · Doctorado en Ingeniería, Universidad del Valle
**Autor:** Germán Ávila Rodríguez
**Propuesta:** *Redes complejas de sismicidad como generador de escenarios y redes neuronales auto-normalizadas para la zonificación probabilística del riesgo sísmico urbano: el caso de Santiago de Cali*

> Las cifras son de la **corrida de referencia** (modo normal: 3 SNN, 3 bosques, semilla 2026). Con `MODO_RAPIDO = True` cambian un poco.
> Las figuras se leen desde `salidas/`: si las abres en la vista previa de Markdown de VS Code (`Ctrl+Shift+V`), se ven dentro de la guía.

---

## Índice

0. [El problema y las dos preguntas](#0-el-problema-y-las-dos-preguntas)
1. [Preparación: chunks 0 y P](#1-preparación-chunks-0-y-p)
2. [Paso 1 · Datos y EDA: B1, B2, EDA 1–5](#2-paso-1--datos-y-eda)
3. [Pasos 2 y 3 · Entrenamiento: B2 variables, B3, B4, B5](#3-pasos-2-y-3--entrenamiento)
4. [Paso 4 · Comparación: B6 (pregunta 2)](#4-paso-4--comparación-pregunta-2)
5. [Paso 5 · Zonificación: B7](#5-paso-5--zonificación-b7)
6. [Paso 6 · Red sísmica: A1–A6 (pregunta 1)](#6-paso-6--red-sísmica-de-pequeño-mundo-pregunta-1)
7. [Paso 7 · Caminata → SNN: G](#7-paso-7--caminata-aleatoria--snn-entrenada-g)
8. [Cierre: C, D, E, F](#8-cierre-c-d-e-f)
9. [Limitaciones](#9-limitaciones)
10. [Glosario](#10-glosario)

---

## 0. El problema y las dos preguntas

Después del sismo M7,4 del 10 de agosto de 2026 (San José del Palmar, intraplaca, ≈ 105 km de profundidad), Cali registró aceleraciones mayores en suelos blandos que en roca. La propuesta busca **estimar la probabilidad de riesgo sísmico por microzona** según la magnitud del sismo y el tipo de suelo.

| Pregunta | Qué compara | Dónde |
|---|---|---|
| **1** | ¿Una caminata aleatoria sobre la red sísmica de pequeño mundo reproduce mejor la sismicidad que un muestreo independiente de Poisson? | Parte A (A1–A6) |
| **2** | ¿Una red neuronal auto-normalizada (SNN) supera a un bosque aleatorio en F1 de las clases Alto y Muy alto? | Parte B (B2–B6) |

### El recorrido en 7 pasos

| Paso | Qué se hace | Chunks | ¿Entrena? |
|---|---|---|---|
| 1 | Datos y EDA | B1, B2, EDA 1–5 | No |
| 2 | Red neuronal auto-normalizada (SNN) | B3, B4 | **Sí** (3 semillas) |
| 3 | Bosque aleatorio (línea base) | B5 | **Sí** (3 semillas) |
| 4 | Comparar SNN y bosque (pregunta 2) | B6 | No |
| 5 | Mapa de probabilidad por microzona | B7 | No |
| 6 | Red sísmica de pequeño mundo y generadores (pregunta 1) | A1–A6 | No (se simula) |
| 7 | La caminata genera sismos y la SNN ya entrenada los evalúa | G | No (solo predice) |

En total se entrenan **6 modelos**: 3 SNN y 3 bosques, réplicas con semillas distintas para medir la variabilidad.

### La cadena física que el modelo aprende

**fuente → trayectoria → sitio**

1. **Fuente:** el sismo (magnitud M, profundidad, ubicación).
2. **Trayectoria:** la onda se atenúa con la distancia. Se calcula con ecuaciones de atenuación (GMPE) para sismos intraplaca: BC Hydro 2016 y Zhao 2006.
3. **Sitio:** el suelo de cada microzona amplifica la onda. Los suelos blandos y gruesos amplifican más.

El resultado es el **índice de demanda** DI = Sa(T_b) / Sa_ref, la aceleración que siente un edificio dividida por la de diseño de la norma NSR-10. T_b = 0,1 × pisos es el periodo del edificio.

| Clase | DI |
|---|---|
| Bajo | < 0,25 |
| Moderado | 0,25 – 0,5 |
| Alto | 0,5 – 1 |
| Muy alto | ≥ 1 (supera el espectro de diseño) |

---

## 1. Preparación: chunks 0 y P

### Chunk 0 · Dependencias

**Qué hace.** Revisa que el Python del kernel tenga las librerías del modelo y, si falta alguna, la instala.

1. Un diccionario `módulo → paquete de pip`. Casi siempre coinciden; la excepción es `sklearn`, que se instala como `scikit-learn`.
2. `importlib.util.find_spec` pregunta si cada módulo existe (`None` = no está).
3. Si falta algo, ejecuta `python -m pip install` con `sys.executable`, el **mismo Python del kernel**. Así no se instala en otro Python por error, que fue la causa del error de `networkx` del principio.
4. Imprime la versión de cada librería y la ruta del Python.

**Qué mirar.** Las versiones y la ruta del kernel. Si instaló algo: **Restart** y volver a correr.

| Librería | Para qué |
|---|---|
| numpy | Toda la matemática; la SNN está escrita en numpy puro |
| pandas | Tablas: catálogo, escenarios, resultados |
| matplotlib | Todas las figuras y mapas |
| networkx | La red sísmica |
| scipy | Correlación de Spearman y pruebas KS |
| scikit-learn | Bosque aleatorio, partición por sismo y métricas |
| IPython | Mostrar tablas en el notebook |

### Chunk P · Librerías

**networkx** (`nx`): grafos (redes de nodos y enlaces).

| Función | Uso en el modelo |
|---|---|
| `nx.Graph()`, `add_edges_from` | Crea la red y une la celda de cada sismo con la del siguiente |
| `nx.average_clustering` | **C**, agrupamiento |
| `nx.average_shortest_path_length` | **L**, camino medio |
| `nx.connected_components` | Componente más grande, donde se mide L |
| `nx.gnm_random_graph(n, m)` | Red aleatoria de referencia (Erdős–Rényi) para el índice S |
| `nx.betweenness_centrality` | Intermediación: celdas puente |
| `nx.community.greedy_modularity_communities` | Comunidades de celdas |

**scipy.stats:**

| Función | Dónde | Qué hace |
|---|---|---|
| `spearmanr` | EDA 4, A6 | Correlación por rangos (−1 a 1); capta relaciones no lineales pero monótonas |
| `ks_2samp` | A6 | Kolmogorov–Smirnov: distancia máxima entre dos distribuciones acumuladas (0 = idénticas) |

**scikit-learn:**

- `RandomForestClassifier`: el bosque aleatorio (ver B5).
- `GroupShuffleSplit`: partición que respeta grupos (ver B2 variables).
- Métricas: `accuracy_score`, `f1_score`, `confusion_matrix` y `brier_score_loss` (ver B6).

### Chunk P · Rutas, parámetros y funciones de apoyo

Es el **panel de control**: se cambia aquí y se vuelven a correr los chunks que dependen del cambio.

**Modo de ejecución**
- `INTERACTIVO = "ipykernel" in sys.modules`: `True` en el notebook, `False` si se corre como `python zonificacion_cali.py`.
- En script, `matplotlib.use("Agg")`: no abre ventanas, solo guarda las figuras.

**Rutas**
- `BASE`: carpeta del archivo (script) o carpeta abierta en VS Code (notebook).
- `_CANDIDATAS`: lugares donde puede estar la carpeta de datos (`datos/`, `Datos_Sismo/`, la carpeta hermana, tu Drive y el laboratorio).
- `DATOS`: la primera candidata con `catalogo-usgs-20210119.csv`. Si ninguna sirve, el `assert` lista dónde buscó; se corrige con `RUTA_DATOS = Path(r"...")`.
- `SALIDAS`: carpeta `salidas/`.

**Parámetros generales**

| Parámetro | Valor | Qué controla |
|---|---|---|
| `SEMILLA` | 2026 | Fija el azar para repetir resultados |
| `EJECUTAR_PARTE_A` | True | `False` salta la red sísmica y la caminata |
| `NSIM_NULOS` | 30 | Redes aleatorias por tamaño de celda (el artículo usa 80) |
| `REPS_P1` | 20 | Catálogos sintéticos por generador |
| `TAMANOS_CELDA` | 0,25 / 0,5 / 1,0° | ≈ 28, 56 y 111 km (1° ≈ 111 km) |
| `CORTE_P1` | 2009-01-01 | Ajuste con 1977–2008, evaluación con 2009–2021 |

**Parámetros de la SNN** (equivalente a `SNNnet[0.01, 50, 8]` de la clase)

| Parámetro | Valor | Significado |
|---|---|---|
| `SNN_ANCHO` | 50 | Neuronas por capa |
| `SNN_PROFUNDIDAD` | 8 | Capas ocultas |
| `SNN_DROPOUT` | 0,01 | Fracción de neuronas apagadas al azar al entrenar |
| `SNN_EPOCAS` | 40 | Máximo de pasadas completas |
| `SNN_LOTE` | 512 | Filas por actualización de pesos |
| `SNN_LR` | 0,001 | Tasa de aprendizaje (Adam) |
| `SNN_PACIENCIA` | 8 | Parada temprana |
| `SEMILLAS_SNN`, `SEMILLAS_RF` | (1, 2, 3) | Réplicas |

**`MODO_RAPIDO = True`**: 5 redes aleatorias, un tamaño de celda, 1 SNN de 12 épocas y 1 bosque. Unos 1 minuto en total.

**`ESCENARIOS_SIM`**: tuplas `(nombre, M, lat, lon, profundidad, pisos)` que evalúa el chunk D.

**Funciones de apoyo**

| Función | Para qué |
|---|---|
| `mostrar(x)` | Tabla con formato (notebook) o impresa (script) |
| `ver()` | Muestra la figura (notebook) o la cierra (script) |
| `haversine(lat1, lon1, lat2, lon2)` | Distancia en km sobre la Tierra (radio 6371 km) |
| `dibujar_geojson(ax, ruta)` | Dibuja comunas o municipios con matplotlib puro, sin geopandas |

---

## 2. Paso 1 · Datos y EDA

### B1 · Estaciones de Cali 2026

**Qué hace.** Carga los registros de las 7 estaciones acelerográficas de Cali (Informe #1 Univalle–OSSO).

**Conceptos**
- **PGA** (*peak ground acceleration*): aceleración máxima del suelo, en fracciones de la gravedad g.
- **Sa(T)**: aceleración espectral, la que siente una estructura con periodo T. `Sa05`, `Sa10` y `Sa20` son a 0,5, 1 y 2 s.
- **T₀**: periodo fundamental del suelo. Suelos blandos y gruesos → T₀ largo.

| Estación | Zona | Suelo | PGA (g) |
|---|---|---|---|
| RAC03 | Zona 3 | Piedemonte | 0,29 |
| IMBA | Zona 4C | Abanico de Cañaveralejo | 0,19 |
| COALA | Zona 6 | Llanura aluvial | 0,17 |
| CLOCC | Zona 4A | Abanico medio | 0,12 |
| NOVA, JARC | Zona 4D | Abanico de Meléndez y Lili | 0,10 |
| SOLEV | Zona 1 | Cerros (roca) | 0,04 |

### B1 · Mapa de estaciones y colapsos

**Qué hace.** Dibuja las comunas, las estaciones (tamaño = PGA) y los 41 colapsos registrados con coordenadas en Cali, y compara la PGA de cada estación con la roca de Trujillo (0,13 g a 86 km).

**Lectura.** Cali, a unos 175 km del epicentro, superó en varias estaciones a una estación en roca mucho más cercana: es el **efecto de sitio**. Es contexto observado, no una predicción.

![B1](salidas/B1_cali_2026.png)

### B2 · Cargar escenarios simulados

**Qué hace.** Lee el dataset de entrenamiento: **10 000 sismos simulados × 6 microzonas = 60 000 filas**.

| Grupo | Columnas |
|---|---|
| Sismo | `M`, `prof_km`, `repi_km` (distancia epicentral), `azimut` |
| Suelo de la zona | `T0_min`, `T0_max`, `T0_rep`, `esp_terciario_m`, `esp_basamento_m`, `suelo` |
| Edificio | `pisos`, `Tb_s` |
| Movimiento calculado | `lnPGA`, `lnSA05`, `lnSA10`, `lnSA20`, `DI` |
| Objetivo | `clase` |

**De dónde salen.** Se generaron con `generar_escenarios.py`: magnitudes según Gutenberg-Richter (b = 0,92 nacional), ubicaciones y profundidades intraplaca, GMPE de OpenQuake y amplificación por microzona calibrada con los registros de 2026.

![B2](salidas/B2_escenarios.png)

### EDA 1 · Calidad

**Qué hace.** Tamaño, tipos, nulos, duplicados, rangos y coherencia entre la clase y los umbrales de DI.

**Resultado.** 60 000 × 20, 10 000 sismos con 6 filas cada uno. 0 nulos, 0 duplicados, 0 infinitos. La clase coincide con los umbrales de DI en el **100 %** de las filas.

| Variable | Mínimo | Mediana | Máximo |
|---|---|---|---|
| M | 5,50 | 5,82 | 7,90 |
| prof_km | 50 | 125,7 | 200 |
| repi_km | 0,9 | 166,2 | 447,5 |
| pisos | 2 | 6 | 10 |
| DI | 0,000 | 0,076 | 47,3 |

### EDA 2 · Distribuciones

**Qué hace.** Histogramas de magnitud y profundidad (una por sismo), distancia, pisos, ln PGA y log10 DI.

**Lectura**
- La magnitud **decae exponencialmente**, como Gutenberg-Richter: muchos sismos moderados y pocos grandes.
- La profundidad tiene un **pico en 50 km**, el límite inferior de la simulación (truncamiento).
- Los pisos son uniformes de 2 a 10.
- ln PGA y log10 DI son casi normales; la mayoría de escenarios quedan por debajo de DI = 1.

![EDA2](salidas/EDA2_distribuciones.png)

### EDA 3 · Balance de clases

| Clase | Filas | % |
|---|---|---|
| Bajo | 47 922 | 79,9 |
| Moderado | 6 451 | 10,8 |
| Alto | 3 396 | 5,7 |
| Muy alto | 2 231 | 3,7 |

La razón entre la clase más grande y la más pequeña es **21,5:1**. Alto y Muy alto suman solo el **9,4 %**.

| Zona | % Alto + Muy alto |
|---|---|
| Zona 3 · Piedemonte | 21,0 |
| Zona 4C · Abanico de Cañaveralejo | 12,9 |
| Zona 6 · Llanura aluvial | 11,7 |
| Zona 4D · Abanico de Meléndez y Lili | 5,8 |
| Zona 4A · Abanico medio | 4,5 |
| Zona 1 · Cerros (roca) | 0,5 |

**Consecuencia.** Un modelo que diga siempre "Bajo" acertaría el 80 %. Por eso se usan **pesos de clase** y se evalúa con **F1**, no con exactitud.

### EDA 4 · Relaciones con la demanda

**Qué hace.** Correlación de Spearman de cada variable con ln(DI), demanda por microzona y atenuación con la distancia.

**Lectura**
- Más **magnitud** y más **espesor de suelo** → más demanda.
- Más **distancia** (ρ ≈ −0,42) y más **profundidad** → menos demanda.
- Orden de las zonas por demanda mediana: Zona 1 < 4A < 4D < 6 < 4C < 3.

![EDA4](salidas/EDA4_relaciones.png)

### EDA 5 · Alertas para el entrenamiento

| Alerta | Resultado | Implicación |
|---|---|---|
| Suelo constante por zona | Solo 6 combinaciones de suelo | El modelo puede estar identificando la zona más que el suelo |
| Variables redundantes | `Tb_s` = 0,1 × `pisos` (ρ = 1,00); `T0_min`, `T0_max` ≈ `T0_rep`; `esp_terciario` ≈ `esp_basamento` | Se podrían quitar sin perder información |
| Fuga de información | Ninguna: lnPGA, lnSA y DI no entran como variables | Un `assert` lo verifica en el chunk siguiente |
| Truncamiento | 4,4 % de los sismos en 50 km | Pico artificial en la profundidad |
| Extrapolación | «Intraplaca bajo Cali» queda a 0 km, fuera del rango de distancia | Su resultado debe tomarse con cautela |

---

## 3. Pasos 2 y 3 · Entrenamiento

### B2 · Variables, partición y estandarización

**Matriz de entrada: 17 variables**
- Sismo: `M`, `prof_km`, `ln_repi` (logaritmo de la distancia, porque la atenuación es logarítmica).
- Azimut: `az_sin` y `az_cos`. Se codifica con seno y coseno porque es circular: 359° y 1° están cerca.
- Suelo: `T0_min`, `T0_max`, `esp_terciario_m`, `esp_basamento_m` y `suelo_0` … `suelo_5` (*one-hot*: una columna 0/1 por tipo).
- Edificio: `pisos`, `Tb_s`.

**Partición por sismo** con `GroupShuffleSplit`: las 6 filas de un sismo quedan del mismo lado, para evitar fuga de información.

| Conjunto | Filas | Uso |
|---|---|---|
| Entrenamiento | 42 000 (70 %) | Ajustar los pesos |
| Validación | 6 000 (10 %) | Parada temprana de la SNN |
| Prueba | 12 000 (20 %) | Comparar los modelos (pregunta 2) |

**Estandarización.** Cada variable se transforma a (x − media) / desviación, usando solo las del entrenamiento. Las redes aprenden mejor con entradas de escala similar.

**Pesos de clase** = N / (K · n_c):

| Bajo | Moderado | Alto | Muy alto |
|---|---|---|---|
| 0,31 | 2,35 | 4,39 | 6,92 |

Un error en "Muy alto" cuesta unas 22 veces más que uno en "Bajo".

### B3 · SNN desde cero

**Arquitectura.** 17 entradas → 8 capas × (Lineal de 50 → **SELU** → **AlphaDropout**) → Lineal de 4 → **softmax** → probabilidad de cada clase.

**Conceptos**

| Concepto | Qué es |
|---|---|
| **SELU** | Activación λ·z si z > 0; λ·α·(eᶻ − 1) si z ≤ 0, con λ ≈ 1,0507 y α ≈ 1,6733. Sus constantes hacen que las activaciones tiendan a media 0 y varianza 1 |
| **Inicialización LeCun** | Pesos iniciales ~ Normal(0, 1/n_entradas). Necesaria para que SELU auto-normalice |
| **AlphaDropout** | Dropout compatible con SELU: en vez de poner neuronas en 0, las pone en −λα y corrige para conservar media y varianza |
| **Softmax** | Convierte las 4 salidas en probabilidades que suman 1 |
| **Entropía cruzada ponderada** | La pérdida: −log(probabilidad de la clase correcta), multiplicada por el peso de la clase |
| **Retropropagación** | Regla de la cadena capa por capa, desde la salida hacia atrás, para obtener el gradiente de la pérdida respecto a cada peso |
| **Adam** | Gradiente descendente con momento (promedio de gradientes) y escala adaptativa por parámetro |

### B3 · Verificación del gradiente

**Qué hace.** Compara el gradiente de la retropropagación con el numérico: (L(w + h) − L(w − h)) / 2h, con h = 10⁻⁵.

**Resultado.** Error relativo máximo **1,9 × 10⁻¹⁰** → la retropropagación está bien programada. El umbral de aceptación es 10⁻⁵.

### B3 · Demostración de auto-normalización

**Qué hace.** Pasa datos aleatorios por 32 capas sin entrenar con SELU, ReLU y tanh, y mide la media y la varianza en cada capa.

| Activación | Varianza en la capa 32 |
|---|---|
| SELU | **0,925** (media −0,028) |
| ReLU | 9,4 × 10⁻¹⁰ (se apaga) |
| tanh | 0,009 (se apaga) |

**Lectura.** Solo SELU mantiene la señal cerca de media 0 y varianza 1 en una red profunda, sin *batch normalization*. Eso es lo que significa **auto-normalizada**.

![B3](salidas/B3_autonormalizacion.png)

### B4 · Entrenar la SNN ✔️

**Qué hace.** Para cada semilla:
1. Baraja el entrenamiento y lo recorre en lotes de 512.
2. En cada lote: *forward* → pérdida → retropropagación → actualización con Adam.
3. Al final de cada época mide el **F1 macro en validación** y guarda los mejores pesos.
4. Si no mejora en 8 épocas, se detiene (**parada temprana**) y recupera los mejores pesos.

| Semilla | Mejor época | F1 macro (validación) |
|---|---|---|
| 1 | 18 | 0,496 |
| 2 | 4 | 0,480 |
| 3 | 11 | 0,495 |

Tiempo total: unos 40 s.

**Lectura de las curvas.** La pérdida de entrenamiento baja. Si la de validación sube mientras la de entrenamiento sigue bajando, hay **sobreajuste**; la parada temprana lo evita.

![B4](salidas/B4_entrenamiento.png)

### B5 · Bosque aleatorio ✔️

**Qué hace.** Entrena 3 bosques de 300 árboles, con hojas de al menos 5 ejemplos y pesos de clase balanceados por submuestra.

**Concepto.** Cada árbol se entrena con una muestra aleatoria de filas (*bootstrap*) y considera un subconjunto aleatorio de variables en cada división. El bosque promedia los votos. Es robusto y casi no requiere ajuste: por eso es una buena **línea base**.

**Importancia de variables (semilla 1)**

| Variable | Importancia |
|---|---|
| M | 0,258 |
| ln_repi | 0,201 |
| prof_km | 0,115 |
| az_cos / az_sin | 0,103 / 0,101 |
| pisos / Tb_s | 0,047 / 0,047 |

La importancia de `pisos` y `Tb_s` se reparte entre las dos porque son la misma información (EDA 5). Las variables de suelo pesan poco por separado porque su efecto se reparte entre las 10 columnas de suelo.

![B5](salidas/B5_importancia_rf.png)

---

## 4. Paso 4 · Comparación (pregunta 2)

### B6 · Métricas

Todo se mide en el conjunto de **prueba** (12 000 filas que ningún modelo vio).

| Métrica | SNN | Bosque |
|---|---|---|
| Exactitud | 0,694 ± 0,017 | **0,760** |
| F1 Bajo | 0,842 | **0,894** |
| F1 Moderado | 0,315 | **0,327** |
| F1 Alto | **0,297** ± 0,014 | 0,263 ± 0,006 |
| F1 Muy alto | **0,545** ± 0,005 | 0,489 ± 0,005 |
| **F1 Alto y Muy alto** | **0,421** ± 0,005 | 0,376 ± 0,006 |
| F1 macro | 0,500 | 0,493 |
| Brier (Alto o Muy alto) | 0,079 ± 0,008 | **0,069** |

**Conceptos**
- **Precisión**: de lo que el modelo llamó "Alto", cuánto lo era.
- **Exhaustividad (*recall*)**: de todo lo que era "Alto", cuánto detectó.
- **F1** = 2 · precisión · exhaustividad / (precisión + exhaustividad).
- **F1 Alto y Muy alto**: promedio del F1 de esas dos clases. Es la métrica de la pregunta 2.
- **Brier** = promedio de (probabilidad − resultado)². Mide calibración; más bajo es mejor.

### B6 · Bootstrap

**Qué hace.** Remuestrea los sismos de prueba **500 veces** con reemplazo (pareado: el mismo remuestreo para los dos modelos, por escenario) y calcula la diferencia de F1 SNN − bosque en cada uno.

**Resultado.** Diferencia **+0,051**, IC 95 % **[+0,029; +0,070]**. El intervalo no incluye el 0 → **la SNN supera al bosque** en las clases altas.

### B6 · Confusión y calibración

- **Matriz de confusión** normalizada por fila: la diagonal es la fracción de aciertos de cada clase real.
- **Diagrama de confiabilidad**: agrupa las predicciones por probabilidad y compara con la frecuencia real. La diagonal punteada es la calibración perfecta.

**Respuesta a la pregunta 2.** La SNN **detecta mejor** el riesgo alto (F1 0,421 frente a 0,376, diferencia significativa), pero sus probabilidades están **peor calibradas** (Brier 0,079 frente a 0,069) y tiene menos exactitud global. La causa son los pesos de clase: empujan la red a sobrestimar el riesgo. Si se quisiera usar la probabilidad tal cual, se recalibraría con regresión isotónica sobre la validación.

![B6](salidas/B6_pregunta2.png)

---

## 5. Paso 5 · Zonificación (B7)

### B7 · Zonificación probabilística

**Qué hace**
1. Define `escenario(M, lat, lon, prof, pisos)`: para un sismo, arma las 6 filas (una por microzona, ubicada en sus estaciones), las pasa por las 3 SNN y promedia la probabilidad de cada clase (**ensamble**).
2. Construye el **mapa de calor** P(Alto o Muy alto) por microzona y rango de magnitud, con los escenarios de prueba y edificios de 4 a 7 pisos.

**Lectura.** El riesgo sube con la magnitud en todas las zonas, pero a ritmos distintos: el piedemonte (Zona 3) y los suelos blandos responden primero; los cerros en roca (Zona 1) casi no cambian.

![B7](salidas/B7_zonificacion_probabilistica.png)

### B7 · Escenario tipo 2026 y mapa

**Qué hace.** Evalúa el sismo tipo 10-ago-2026 (M7,4, 4,99° N, 76,29° O, 103 km, edificio de 5 pisos) y lo compara con la clase observada en los registros.

| Zona | P(Alto o Muy alto) | Clase predicha | Clase observada |
|---|---|---|---|
| Zona 3 · Piedemonte | **95 %** | Muy alto | Muy alto |
| Zona 4C · Cañaveralejo | 86 % | Muy alto | Alto |
| Zona 6 · Llanura aluvial | 85 % | Muy alto | Alto |
| Zona 4A · Abanico medio | 73 % | Alto | Moderado |
| Zona 4D · Meléndez y Lili | 62 % | Alto | Alto / Moderado |
| Zona 1 · Cerros | 17 % | Moderado | Bajo |

**Lectura.** El **orden** de las zonas coincide con lo observado, pero la SNN tiende a predecir **un nivel más alto** (consistente con la calibración de B6).

**Advertencia: la comparación es circular.** La amplificación del suelo se calibró con este mismo sismo. Validar exige registros de otros sismos.

![B7 mapa](salidas/B7_mapa_escenario_2026.png)

### B7 · Probar un escenario propio

Espacio para experimentar. El ejemplo es un sismo tipo Tuluá M6,5 a 120 km y un edificio de 7 pisos: Zona 3 89 %, 4C 83 %, 6 72 %, 4D 66 %, 4A 57 %, Zona 1 8 %.

---

## 6. Paso 6 · Red sísmica de pequeño mundo (pregunta 1)

### A1 · Catálogo y filtro de la clase

**Qué hace.** Carga el catálogo USGS de la clase (9 009 sismos, 1900–2021) y aplica el filtro: latitud < 6,2° (al sur del nido de Bucaramanga), desde 1977 y M ≥ 4. Quedan **3 658 sismos**.

**Lectura del mapa.** Los sismos se alinean con la subducción de la placa de Nazca. La profundidad (color) aumenta hacia el oriente, porque la placa se hunde bajo el continente. Los sismos intraplaca profundos, como el de 2026, están bajo el occidente colombiano. El contorno es el Valle del Cauca.

![A1](salidas/A1_catalogo.png)

### A2 · Gutenberg-Richter

**Ley.** log₁₀ N(≥ M) = a − b·M. El número de sismos decae diez veces por cada b unidades de magnitud.

**Estimador de Aki**: b = log₁₀(e) / (M̄ − (Mc − ΔM/2)), con **Mc = 4,3** (magnitud de completitud: por debajo, el catálogo pierde sismos).

**Resultado.** **b = 0,842** con 3 042 sismos, frente a 0,92 para toda Colombia (León et al., 2018). Un b menor significa, proporcionalmente, más sismos grandes.

![A2](salidas/A2_gutenberg_richter.png)

### A3 · Red sísmica 3D (método de Abe–Suzuki)

**Cómo se construye**
1. Se divide la región en celdas de 0,25° (≈ 28 km), con origen en (−5,99°, −85°), como en `NetToyProblem.nb`.
2. Cada celda tiene 3 pisos de profundidad: ≤ 30 km, 30–100 km y > 100 km.
3. Cada celda con sismos es un **nodo**.
4. Dos sismos **consecutivos en el tiempo** crean un **enlace** entre sus celdas (sin lazos ni enlaces repetidos).

| Medida | Valor |
|---|---|
| Nodos | 1 335 |
| Enlaces | 3 365 |
| Grado medio | 5,04 |
| Componentes | 1 (todo conectado) |
| C (agrupamiento) | 0,039 |
| L (camino medio) | 3,99 saltos |

### A3 · Distancias entre sismos consecutivos

**Resultado.** Mediana **481 km**; el 90 % de los saltos son menores de 1 053 km.

**Lectura.** Los sismos consecutivos suelen estar **lejos** entre sí: la actividad salta entre regiones. Esos saltos largos son los **atajos** que hacen que, con solo unos 4 saltos, se llegue de cualquier celda a cualquier otra. El agrupamiento viene de las celdas que se repiten en secuencias cercanas.

![A3](salidas/A3_distancias.png)

### A4 · Índice de pequeño mundo S

**Fórmula.** S = (C / C_r) / (L / L_r), con C_r y L_r de 30 redes aleatorias Erdős–Rényi con los mismos nodos y enlaces.

| Celda | Nodos | C | C aleatoria | L | L aleatoria | **S** |
|---|---|---|---|---|---|---|
| 28 km | 1 335 | 0,039 | 0,004 | 3,99 | 4,62 | **12,2** |
| 56 km | 634 | 0,133 | 0,015 | 2,97 | 3,12 | **9,3** |
| 111 km | 250 | 0,375 | 0,071 | 2,30 | 2,20 | **5,0** |

**Lectura.** El agrupamiento real es de 5 a 10 veces el de una red aleatoria, con caminos casi igual de cortos. S > 1 en todas las escalas → **red de pequeño mundo**. El efecto es más fuerte con celdas finas.

![A4](salidas/A4_indice_S.png)

### A5 · Centralidad y comunidades

**Conceptos**
- **Intermediación**: fracción de los caminos más cortos que pasan por un nodo. Alta = celda **puente** entre regiones.
- **Comunidades**: grupos de celdas más conectadas entre sí que con el resto. Se encuentran maximizando la **modularidad** (de −0,5 a 1; > 0,3 indica estructura clara).

**Resultado.** **19 comunidades**, modularidad **0,47**. Las celdas de mayor intermediación están en el norte de Perú y sur de Ecuador (≈ −1,6°, −77,7°, a más de 100 km de profundidad) y en el Pacífico frente a Panamá (≈ 5°, −82,6°, superficiales).

![A5](salidas/A5_red_comunidades.png)

### A6 · Generadores de sismos

**Partición temporal.** Ajuste con 1977–2008 (**2 359 sismos**), evaluación con 2009–2021 (**1 299 sismos**, que los generadores no vieron).

| Generador | Cómo produce sismos |
|---|---|
| **Caminata aleatoria** | Cadena de Markov sobre la red: P(j \| i) = n_ij / Σ_k n_ik, la frecuencia observada de pasar de la celda i a la j. Los tiempos se remuestrean de los observados según el paso sea a la misma celda o a otra, lo que conserva las réplicas. La magnitud se toma de las observadas en esa celda |
| **Poisson independiente** | Cada sismo cae en una celda según su frecuencia, sin memoria del anterior. Tiempos exponenciales (CV = 1). Magnitudes Gutenberg-Richter |
| **Nulo de la clase** | Toma las celdas observadas y baraja los tiempos (modelo nulo de `NetToyProblem.nb`) |

### A6 · Evaluación (20 catálogos por generador)

| Métrica | Observado 2009–2021 | Caminata | Poisson | Nulo clase |
|---|---|---|---|---|
| S | 6,56 | **6,23** | 3,88 | 3,61 |
| CV de tiempos | 1,16 | **1,27** | 1,01 | 1,30 |
| ρ intermediación (↑) | 1 | 0,21 | 0,20 | **0,22** |
| KS grados (↓) | 0 | 0,082 | 0,140 | **0,023** |
| KS tiempos (↓) | 0 | 0,115 | 0,176 | **0,111** |
| b | 0,97 | 0,78 | 0,78 | 0,78 |

- **CV de tiempos** = desviación / media de los tiempos entre sismos. Poisson da 1; un valor mayor que 1 indica agrupamiento (réplicas).
- **KS**: distancia entre distribuciones; 0 = idénticas.

### A6 · ¿Quién gana?

Se declara **empate práctico** si la ventaja es menor que una desviación estándar entre réplicas.

| Métrica | Ganador |
|---|---|
| S | Caminata, con **empate práctico** con Poisson (la desviación de S entre réplicas es ≈ 2,4) |
| CV de tiempos | Caminata, empate práctico con el nulo |
| Intermediación | Nulo, empate práctico con la caminata |
| Distribución de grados | **Nulo de la clase**, con claridad |
| Tiempos entre sismos | Nulo, empate práctico con la caminata |
| b | Nulo, empate práctico con la caminata |

**Respuesta a la pregunta 1: mixta.** La caminata aleatoria queda **más cerca en promedio** del S y del CV de tiempos observados, pero sin una ventaja clara por la variabilidad. Poisson es el que peor reproduce la estructura de la red. El nulo de la clase gana con claridad solo en la distribución de grados. Es un resultado exploratorio que justifica seguir investigando, no una conclusión firme.

![A6](salidas/A6_pregunta1.png)

---

## 7. Paso 7 · Caminata aleatoria → SNN entrenada (G)

**Qué hace**
1. La caminata y Poisson generan **30 000 sismos** cada uno.
2. Se toman los que caen en el rango con que se entrenó la SNN: M 5,5–7,9, celdas de 30–100 km (se toma 65 km) o > 100 km (se toma 150 km), y distancia de 1 a 448 km.
3. Para cada sismo y microzona, la SNN **ya entrenada** calcula P(Alto o Muy alto), para un edificio de 5 pisos. **No se reentrena nada.**
4. Se promedia por zona.

**Resultado** (30 000 pasos por generador)

| Zona | Caminata (%) | Poisson (%) |
|---|---|---|
| Zona 3 · Piedemonte | 25,7 | 22,0 |
| Zona 6 · Llanura aluvial | 18,0 | 14,8 |
| Zona 4C · Cañaveralejo | 16,2 | 13,7 |
| Zona 4A · Abanico medio | 9,4 | 6,9 |
| Zona 4D · Meléndez y Lili | 8,0 | 6,2 |
| Zona 1 · Cerros | 0,8 | 0,9 |

Sismos intraplaca con M 5,5–7,9: 1 125 (caminata) y 1 917 (Poisson). De esos, solo llegan a la red los que quedan a menos de 448 km de Cali (el rango de distancia del entrenamiento): alrededor del 1 % de los pasos de la caminata y del 2 % de los de Poisson. Los promedios de la tabla usan solo esos.

**Lectura.** **El mismo orden de zonas** con los dos generadores; la caminata da valores 2 a 4 puntos más altos. Una explicación posible, no verificada, es que la caminata repite más las celdas activas cercanas. Este chunk une las dos preguntas: el generador de la red alimenta al modelo entrenado. El paso siguiente de la investigación sería usar la caminata también para generar el dataset de entrenamiento.

![G](salidas/G_caminata_snn.png)

**En el laboratorio** (`visor/laboratorio.html`, modo Caminata) puedes elegir el número de pasos (500 a 50 000) y la semilla: los sismos se generan en el navegador con el mismo método (cadena de Markov sobre la red ajustada con 1977–2008, y Poisson con Gutenberg-Richter). Con 30 000 pasos, la caminata reproduce los promedios de esta tabla. Cambiar la semilla muestra cuánto varía el resultado por azar.

---

## 8. Cierre: C, D, E, F

### C · Contraste con la red del SGC

**Qué hace.** Compara la PGA registrada en **80 estaciones** del Servicio Geológico Colombiano (evento SGC2026pqqmro) con las GMPE intraplaca (BC Hydro 2016 y Zhao 2006, en roca: Vs30 = 760 m/s).

**Conceptos**
- **Residuo** = ln(observado / predicho por la GMPE). Positivo = se registró más de lo esperado.
- **Término de evento**: residuo medio de la red (≤ 300 km). Indica si este sismo fue más débil o más fuerte que el promedio que predice la GMPE.

**Requisito.** Solo corre si `openquake.engine` está instalado; si no, se salta con un aviso.

**Resultado (corrida con OpenQuake).** Término de evento ≈ **−0,90**: la red nacional registró menos que la GMPE. Cali, en cambio, quedó **por encima**: residuos corregidos de +2,34 (RAC03), +1,90 (IMBA), +1,73 (COALA), +1,31 (NOVA y CLOCC), +1,14 (JARC) y +0,18 (SOLEV, en roca). Esto confirma el **efecto de sitio** de los suelos de Cali.

### D · Simulador de escenarios

**Qué hace.** Evalúa con el ensamble de SNN cada escenario de `ESCENARIOS_SIM` y avisa si alguno extrapola.

| Zona | 10-ago-2026 (M7,4, 105 km) | Centroide SWIFT (M7,5) | Tipo Tuluá 1925 (M6,1) | Bajo Cali (M7,0) ⚠ |
|---|---|---|---|---|
| Zona 3 | 0,95 | 0,98 | 0,75 | 0,99 |
| Zona 4C | 0,86 | 0,95 | 0,54 | 0,96 |
| Zona 6 | 0,85 | 0,96 | 0,62 | 0,97 |
| Zona 4A | 0,73 | 0,92 | 0,40 | 0,78 |
| Zona 4D | 0,62 | 0,85 | 0,35 | 0,95 |
| Zona 1 | 0,17 | 0,42 | 0,04 | 0,73 |

⚠ «Bajo Cali» extrapola en distancia (0 km): la red nunca vio un sismo tan cercano.

**Para agregar un escenario:** editar `ESCENARIOS_SIM` en P y volver a correr D y E.

![D](salidas/D_simulaciones.png)

### E · Exportación para el visor

| Archivo | Contenido |
|---|---|
| `zonificacion_cali.geojson` | Un punto por microzona con P(Alto o Muy alto) por rango de magnitud, escenario 2026 y clase observada |
| `simulaciones_cali.json` | Resultado de cada escenario del chunk D |
| `red_sismica.geojson` | Nodos (intermediación, comunidad, grado) y enlaces de la red |
| `zonificacion-data.js` | Todo lo anterior en `window.ZONIFICACION_CALI`, para abrir el visor con doble clic |

### F · Resumen y artefactos

Imprime las respuestas a las preguntas 1 y 2, y guarda:
- `snn_pesos_semilla1.npz`: pesos de la SNN.
- `snn_estandarizacion.json`: medias y desviaciones para estandarizar datos nuevos.
- `resultados_pregunta1.csv`, `resultados_pregunta2.csv` e `indice_S.csv`.

---

## 9. Limitaciones

- **Datos simulados.** El entrenamiento usa escenarios simulados, no registros.
- **Calibración con un solo sismo.** La amplificación por microzona se calibró con el sismo de 2026; compararse con él es circular.
- **Espectro provisional.** La referencia es el espectro NSR-10 para suelo tipo B; habría que usar los espectros de la microzonificación de Cali.
- **Puntos, no polígonos.** Cada microzona se representa por sus estaciones; hay datos para 6 de las 10 zonas.
- **Dos módulos aún separados.** La caminata no genera todavía el dataset de entrenamiento; el chunk G solo la usa para evaluar.
- **b nacional.** Los escenarios usan b = 0,92; el valor local es 0,84.
- **Alcance.** Es un ejercicio académico exploratorio; no sustituye la microzonificación oficial ni la NSR-10.

---

## 10. Glosario

| Término | Significado |
|---|---|
| **Alpha Dropout** | Dropout compatible con SELU que conserva media y varianza |
| **Adam** | Optimizador de gradiente con momento y escala adaptativa |
| **Atajo** | Enlace de largo alcance que acorta los caminos de una red |
| **Bootstrap** | Remuestreo con reemplazo para estimar la incertidumbre de una métrica |
| **Brier** | Promedio de (probabilidad − resultado)²; mide calibración |
| **C (agrupamiento)** | Probabilidad de que dos vecinos de un nodo también estén conectados |
| **Calibración** | Que las probabilidades predichas coincidan con las frecuencias reales |
| **Cadena de Markov** | Proceso donde el siguiente estado depende solo del actual |
| **CV** | Coeficiente de variación: desviación / media |
| **DI** | Índice de demanda: Sa del sitio / Sa de diseño |
| **Dropout** | Apagar al azar neuronas al entrenar, contra el sobreajuste |
| **Efecto de sitio** | Amplificación de las ondas por suelos blandos |
| **Ensamble** | Promedio de varios modelos (aquí, las 3 SNN) |
| **Época** | Una pasada completa por los datos de entrenamiento |
| **Erdős–Rényi** | Red aleatoria con n nodos y m enlaces al azar |
| **Estandarizar** | Llevar cada variable a media 0 y desviación 1 |
| **Exhaustividad (*recall*)** | De lo que era la clase, cuánto detectó el modelo |
| **F1** | 2 · precisión · exhaustividad / (precisión + exhaustividad) |
| **Fuga de información** | Información de la prueba que se cuela en el entrenamiento |
| **GMPE** | Ecuación de predicción del movimiento del suelo (atenuación) |
| **Gutenberg-Richter** | log₁₀ N(≥ M) = a − b·M |
| **Haversine** | Fórmula de la distancia sobre una esfera |
| **Intermediación** | Fracción de caminos más cortos que pasan por un nodo |
| **Intraplaca** | Sismo dentro de la placa que se hunde, a profundidad intermedia |
| **KS (Kolmogorov–Smirnov)** | Distancia máxima entre dos distribuciones acumuladas |
| **L (camino medio)** | Saltos promedio entre dos nodos |
| **Lote (*batch*)** | Grupo de filas con que se actualizan los pesos |
| **Mc** | Magnitud de completitud del catálogo |
| **Modularidad** | Qué tan bien se separa una red en comunidades |
| **One-hot** | Una columna 0/1 por categoría |
| **Parada temprana** | Detener el entrenamiento cuando la validación deja de mejorar |
| **PGA** | Aceleración máxima del suelo |
| **Precisión** | De lo que el modelo llamó una clase, cuánto lo era |
| **Red de pequeño mundo** | C alto y L corto a la vez |
| **Residuo** | ln(observado / predicho) |
| **Retropropagación** | Regla de la cadena para calcular gradientes capa por capa |
| **S (índice de pequeño mundo)** | (C / C_aleatoria) / (L / L_aleatoria); S > 1 = pequeño mundo |
| **Sa(T)** | Aceleración espectral para periodo T |
| **SELU** | Activación auto-normalizante de las SNN |
| **Semilla** | Número que fija el azar para repetir un resultado |
| **SNN** | *Self-Normalizing Network*, red neuronal auto-normalizada |
| **Sobreajuste** | Memorizar el entrenamiento y fallar con datos nuevos |
| **Softmax** | Convierte salidas en probabilidades que suman 1 |
| **Spearman** | Correlación por rangos |
| **T₀** | Periodo fundamental del suelo |
| **Tasa de aprendizaje** | Tamaño de cada ajuste de los pesos |
| **Término de evento** | Residuo medio de un sismo frente a la GMPE |
