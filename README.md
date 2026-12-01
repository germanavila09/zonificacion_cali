# Zonificación sísmica probabilística de Cali

**GeoRiesgo · Laboratorio TerrarIA · Universidad del Valle**

Germán Ávila Rodríguez | Doctorado en Ingeniería | Fundamentos de Computación Inteligente | 2026

[![Piloto](https://img.shields.io/badge/Piloto-Cloudflare%20Pages-orange)](https://477154ff.modelo-zonificacion-cali.pages.dev/) ![Python](https://img.shields.io/badge/Python-3.11-blue)

## Explora el proyecto

| Recurso | Acceso |
|---|---|
| Portal web | [Abrir piloto](https://477154ff.modelo-zonificacion-cali.pages.dev/) |
| Visor y laboratorio 3D | [Explorar escenarios](https://477154ff.modelo-zonificacion-cali.pages.dev/laboratorio) |
| Simulación paso a paso | [Recorrer metodología](https://477154ff.modelo-zonificacion-cali.pages.dev/simulacion_paso_a_paso) |
| Informe técnico | [Leer PDF](github_upload/Informe_tecnico_integral_sismicidad_Cali_German_Avila.pdf) |
| Notebook | [Código y resultados](github_upload/zonificacion_cali.ipynb) |
| Guía conceptual | [Leer guía](github_upload/Guia_conceptos.md) |
| Documentación técnica | [README detallado](github_upload/README.md) |

## Objetivo

Explorar la estructura espacio-temporal de la sismicidad y estimar la demanda sísmica relativa por microzona y barrio de Cali mediante redes complejas y aprendizaje automático. El modelo evalúa escenarios hipotéticos; no predice cuándo ocurrirá un terremoto.

## Metodología

```mermaid
flowchart TD
 A[Catálogo sísmico] --> B[Red de mundo pequeño]
 B --> C[Caminata aleatoria]
 C --> D[Escenarios simulados]
 E[Suelo, distancia y edificio] --> D
 D --> F[SNN y Random Forest]
 F --> G[Mapas y laboratorio]
```

- Catálogo USGS: 9.009 eventos (1900–2021); análisis de red observado 2009–2021.
- 60.000 registros simulados: 10.000 sismos × 6 microzonas.
- SNN auto-normalizada en NumPy: 17 entradas, ocho capas de 50 neuronas y cuatro clases de salida.
- Comparación con Random Forest y generadores de referencia.
- Contraste con registros de aceleración del SGC y estaciones locales.

## Resultados experimentales

| Métrica | SNN | Random Forest |
|---|---:|---:|
| Exactitud | 0,694 | 0,760 |
| F1 macro | 0,500 | 0,493 |
| F1 Alto y Muy alto | 0,421 | 0,376 |
| Brier alto (menor es mejor) | 0,079 | 0,069 |

La SNN mejora el F1 de las clases altas en esta evaluación; el bosque presenta mayor exactitud y menor Brier. El índice de mundo pequeño observado fue 6,564; la caminata aleatoria obtuvo 6,233 en promedio frente a 3,884 del modelo Poisson independiente.

![Zonificación probabilística](github_upload/salidas/B7_zonificacion_probabilistica.png)

![Comparación de modelos](github_upload/salidas/B6_pregunta2.png)

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| [datos/](github_upload/datos/) | Catálogos, escenarios y capas geográficas |
| [salidas/](github_upload/salidas/) | Figuras, métricas y modelos |
| [visor/](github_upload/visor/) | Aplicaciones HTML y datos para inferencia |
| [zonificacion_cali.py](github_upload/zonificacion_cali.py) | Pipeline de análisis |
| [snn_nucleo.py](github_upload/snn_nucleo.py) | Núcleo de la red |
| [entrenar_local.py](github_upload/entrenar_local.py) | Entrenamiento configurable |

## Reproducción local

```bash
git clone https://github.com/germanavila09/zonificacion_cali.git
cd zonificacion_cali/github_upload
conda env create -f environment.yml
conda activate zonificacion-cali
python servir_visor.py
```

Abre el notebook con el entorno configurado para reproducir el análisis por etapas. OpenQuake es opcional para regenerar escenarios y realizar el contraste GMPE. El piloto público ejecuta inferencia en el navegador; el entrenamiento Python requiere ejecución local.

## Alcance y limitaciones

Ejercicio académico experimental. No sustituye evaluaciones oficiales de amenaza o riesgo sísmico, estudios de ingeniería estructural ni decisiones de emergencia. Las probabilidades representan clases de demanda bajo los supuestos del modelo, no probabilidades de ocurrencia de terremotos o colapso real. El registro operativo de edificaciones colapsadas no se redistribuye en esta copia pública. Consultar el informe técnico para fuentes, supuestos y limitaciones.

## Autor

**Germán Ávila Rodríguez** — Universidad del Valle, Doctorado en Ingeniería, Laboratorio TerrarIA / GeoRiesgo.
