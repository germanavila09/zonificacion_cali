"""Sirve los visores por HTTP en tu equipo y permite entrenar modelos desde el navegador.

Uso (desde la carpeta modelo_zonificacion_cali, con el entorno activo):
    python servir_visor.py                 # abre http://127.0.0.1:8765/laboratorio.html
    python servir_visor.py --puerto 9000 --no-abrir

Páginas:
    /laboratorio.html          laboratorio de escenarios en una pantalla (3D, mapas, entrenamiento)
    /simulacion_paso_a_paso.html  recorrido explicado en 7 pasos
API (solo responde en 127.0.0.1):
    GET  /api/estado           ¿hay un entrenamiento en curso?, registro y último modelo
    POST /api/entrenar         {"nombre", "ancho", "capas", "dropout", "epocas", "lote", "lr", "paciencia", "semillas", "bosque"}
Solo usa la biblioteca estándar de Python. Detener con Ctrl+C.
"""
import argparse, http.server, json, os, re, subprocess, sys, threading, time, webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
VISOR = BASE / "visor"
ESTADO = {"entrenando": False, "nombre": None, "inicio": None, "log": [], "ultimo": None, "error": None}
CANDADO = threading.Lock()

# rangos permitidos: el navegador no puede pedir nada fuera de esto
RANGOS = {"ancho": (int, 4, 256), "capas": (int, 1, 16), "dropout": (float, 0.0, 0.3), "epocas": (int, 1, 200),
          "lote": (int, 32, 4096), "lr": (float, 1e-5, 0.05), "paciencia": (int, 1, 50)}


def argumentos(p):
    nombre = str(p.get("nombre") or "").strip() or time.strftime("modelo_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", nombre):
        raise ValueError("El nombre solo puede tener letras sin tilde, números, guion y guion bajo (máximo 40).")
    args = ["--nombre", nombre]
    for k, (tipo, lo, hi) in RANGOS.items():
        if k in p and p[k] not in (None, ""):
            v = tipo(p[k])
            if not lo <= v <= hi: raise ValueError(f"{k} debe estar entre {lo} y {hi}.")
            args += [f"--{k}", str(v)]
    sem = p.get("semillas") or [1, 2, 3]
    sem = [int(s) for s in sem][:5]
    if not sem or any(s < 0 or s > 9999 for s in sem): raise ValueError("Semillas inválidas.")
    args += ["--semillas", *map(str, sem)]
    if p.get("bosque"): args.append("--bosque")
    return nombre, args


def entrenar(nombre, args):
    cmd = [sys.executable, "-u", str(BASE / "entrenar_local.py"), *args, "--visor", str(VISOR)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        proc = subprocess.Popen(cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", env=env)
        for linea in proc.stdout:
            with CANDADO:
                ESTADO["log"].append(linea.rstrip()); ESTADO["log"] = ESTADO["log"][-200:]
        codigo = proc.wait()
        with CANDADO:
            if codigo == 0: ESTADO["ultimo"] = nombre
            else: ESTADO["error"] = f"El entrenamiento terminó con código {codigo}. Revisa el registro."
    except Exception as e:
        with CANDADO: ESTADO["error"] = str(e)
    finally:
        with CANDADO: ESTADO["entrenando"] = False


class Manejador(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=str(VISOR), **k)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()

    def log_message(self, fmt, *a):
        if "/api/estado" not in (a[0] if a else ""): super().log_message(fmt, *a)

    def _json(self, obj, codigo=200):
        datos = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(datos))); self.end_headers(); self.wfile.write(datos)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(302); self.send_header("Location", "/laboratorio.html"); self.end_headers(); return
        if self.path.startswith("/api/estado"):
            with CANDADO: return self._json(dict(ESTADO, disponible=True))
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/entrenar": return self._json({"error": "Ruta no encontrada."}, 404)
        try:
            largo = int(self.headers.get("Content-Length") or 0)
            if largo > 10000: raise ValueError("Petición demasiado grande.")
            nombre, args = argumentos(json.loads(self.rfile.read(largo) or b"{}"))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._json({"error": str(e)}, 400)
        with CANDADO:
            if ESTADO["entrenando"]: return self._json({"error": f"Ya hay un entrenamiento en curso ({ESTADO['nombre']})."}, 409)
            ESTADO.update(entrenando=True, nombre=nombre, inicio=time.strftime("%H:%M:%S"), log=[], error=None)
        threading.Thread(target=entrenar, args=(nombre, args), daemon=True).start()
        return self._json({"ok": True, "nombre": nombre, "orden": "python entrenar_local.py " + " ".join(args)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Servidor local de los visores de zonificación de Cali.")
    ap.add_argument("--puerto", type=int, default=8765); ap.add_argument("--no-abrir", action="store_true")
    a = ap.parse_args()
    if not (VISOR / "laboratorio.html").exists(): sys.exit(f"No encuentro {VISOR / 'laboratorio.html'}")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.puerto), Manejador)
    url = f"http://127.0.0.1:{a.puerto}/laboratorio.html"
    print(f"Visores en {url}  (paso a paso: http://127.0.0.1:{a.puerto}/simulacion_paso_a_paso.html)\nCtrl+C para detener.")
    if not a.no_abrir: threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: print("\nServidor detenido.")
