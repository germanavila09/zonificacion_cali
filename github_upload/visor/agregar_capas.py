# Agrega al paquete del visor (simulacion-data.js) las capas geográficas del Laboratorio TerrarIA:
#   - barrios de Cali (fuentes/barrios_cali.geojson), con la microzona asignada por cercanía a sus estaciones
#   - contornos de intensidad MMI del sismo del 10-ago-2026 (outputs/contornos_mmi.geojson)
# Uso: python agregar_capas.py simulacion-data.js capas/barrios_cali.geojson capas/contornos_mmi.geojson
import sys, json, math
from shapely.geometry import shape, mapping

datos, ruta_barrios, ruta_mmi = sys.argv[1:4]
txt = open(datos, encoding="utf-8").read()
S = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])

def hav(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))

def redondear(c, nd):
    if isinstance(c[0], (int, float)): return [round(c[0], nd), round(c[1], nd)]
    return [redondear(x, nd) for x in c]

zonas = S["zonas"]
feats = []
for f in json.load(open(ruta_barrios, encoding="utf-8"))["features"]:
    g = shape(f["geometry"]).buffer(0)
    c = g.representative_point()
    dist = [(hav(c.y, c.x, z["lat"], z["lon"]), z["zona"]) for z in zonas]
    d, zona = min(dist)
    gs = g.simplify(0.00012, preserve_topology=True)
    feats.append({"type": "Feature",
                  "properties": {"nombre": f["properties"].get("nombre"), "comuna": str(f["properties"].get("comuna")),
                                 "lat": round(c.y, 5), "lon": round(c.x, 5), "zona": zona, "dist_zona_km": round(d, 2)},
                  "geometry": {"type": mapping(gs)["type"], "coordinates": redondear(mapping(gs)["coordinates"], 5)}})
S["barrios"] = {"type": "FeatureCollection", "features": feats,
                "metodo": "Cada barrio toma el suelo de la microzona cuyas estaciones están más cerca de su centro. "
                          "Es una aproximación: no reemplaza los polígonos de la microzonificación oficial."}
mmi = []
for f in json.load(open(ruta_mmi, encoding="utf-8"))["features"]:
    g = shape(f["geometry"]).simplify(0.01, preserve_topology=False)
    mmi.append({"type": "Feature", "properties": {"mmi": f["properties"]["value"], "color": f["properties"].get("color")},
                "geometry": {"type": mapping(g)["type"], "coordinates": redondear(mapping(g)["coordinates"], 3)}})
S["mmi_2026"] = {"type": "FeatureCollection", "features": mmi,
                 "fuente": "Contornos de intensidad (MMI) del sismo del 10-ago-2026 · GeoRiesgo, outputs/contornos_mmi.geojson"}
with open(datos, "w", encoding="utf-8") as fh:
    fh.write("// Datos del visor paso a paso · generado por exportar_visor.py + agregar_capas.py\n")
    fh.write("window.SIM = " + json.dumps(S, ensure_ascii=False, separators=(",", ":")) + ";\n")
import collections
print("barrios:", len(feats), collections.Counter(f["properties"]["zona"] for f in feats))
print("dist máx a su zona (km):", max(f["properties"]["dist_zona_km"] for f in feats))
