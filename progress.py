"""Page de suivi en direct des entraînements (lecture seule) : python progress.py -> http://127.0.0.1:8765"""
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil

from config import RESULTS, ROOT
from run_all import STEPS

PORT = 8765
# nom : (libellé, durée attendue en minutes sur secteur)
INFO = {
    "cls-signs": ("Classifieur de panneaux", 17), "cls-lights": ("Classifieur de feux", 3),
    "h1-unique": ("Détecteur unique, 43 panneaux (H1)", 87), "h1-etage1": ("Détecteur de panneaux, 1 classe (H1)", 62),
    "det-yolo": ("YOLO26", 113), "det-yolo-meteo": ("YOLO26 + météo", 123),
    "det-rtdetr": ("RT-DETR", 215), "det-frcnn": ("Faster R-CNN", 180),
    "h3-jour": ("YOLO26 entraîné de jour (H3)", 42), "h3-jour-meteo": ("YOLO26 de jour + météo (H3)", 48),
    "det-yolo-1280": ("YOLO26 en 1280 px", 145),
    "eval-1280": ("Évaluer YOLO26 sur images 1280 px", 3), "eval-sahi": ("Évaluer YOLO26 par découpage (SAHI)", 25),
    "eval-score": ("Calculer les scores de tous les détecteurs", 3), "eval-vitesse": ("Mesurer la vitesse", 3),
    "eval-f1": ("Chercher le meilleur seuil de chaque détecteur", 1), "eval-systeme": ("Mesurer la vitesse du système complet", 1),
    "eval-h1": ("Tester H1 : un ou deux étages", 3), "eval-reel": ("Tester H3 : jour, nuit et météo réelle", 3),
    "eval-synth": ("Tester la météo simulée", 3), "eval-zero-shot": ("Tester Grounding DINO sans entraînement", 3),
    "eval-cam": ("Visualiser ce que regardent les modèles", 3), "eval-figures": ("Tracer les figures", 3),
}
MODELS = {"yolo26s_bdd_640": "YOLO26", "yolo26s_bdd_640_weather": "YOLO26 + météo", "rtdetr-l_bdd_640": "RT-DETR",
          "fasterrcnn_bdd_640": "Faster R-CNN", "yolo26s_bdd_1280": "YOLO26 en 1280 px",
          "yolo26s_bdd_day_640": "YOLO26 de jour", "yolo26s_bdd_day_640_weather": "YOLO26 de jour + météo"}
for _k, _v in MODELS.items():
    INFO[f"eval-{_k}"], INFO[f"eval-kitti-{_k}"] = (f"Évaluer {_v}", 3), (f"Évaluer {_v} sur KITTI", 3)
CURVE = {"h1-unique": "yolo26s_gtsdb43_1280", "h1-etage1": "yolo26s_gtsdb1_1280", "det-yolo": "yolo26s_bdd_640",
         "det-yolo-meteo": "yolo26s_bdd_640_weather", "det-rtdetr": "rtdetr-l_bdd_640", "det-yolo-1280": "yolo26s_bdd_1280"}
DELIVERABLES = [("Démo vidéo", "demo/sorties/*.mp4"), ("Rapport", "rapport/*.pdf"), ("Présentation PowerPoint", "presentation/*.pptx")]
EPOCH = re.compile(r"(\d+)/(\d+)\s+[\d.]+G\s.*?\s(\d+)/(\d+) ([\d.]+)(it/s|s/it)")
FRCNN = re.compile(r"ép (\d+) (\d+)/(\d+) perte [\d.na]+ \(([\d.]+) min\)")


def tail(path, size=60_000):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode("utf-8", "ignore")


def map50(name):
    run = CURVE.get(name)
    for p in (ROOT / "runs" / run / "results.csv", RESULTS / f"curve_{run}.csv") if run else ():
        rows = [r.split(",") for r in tail(p).splitlines() if r.strip()]
        head = [c.strip() for c in p.open(encoding="utf-8").readline().split(",")] if p.exists() else []
        if len(rows) > 1 and "metrics/mAP50(B)" in head:
            return round(float(rows[-1][head.index("metrics/mAP50(B)")]), 3)
    return None


def current(name, minutes, started):
    """(fraction, minutes restantes, détail) de l'étape en cours."""
    txt = tail(ROOT / "logs" / f"log_{name}.log")
    if name.startswith(("h1-", "h3-", "det-")):
        m = list(EPOCH.finditer(txt))
        if m:
            ep, n, k, tot = map(int, m[-1].group(1, 2, 3, 4))
            v = float(m[-1].group(5))
            speed = v if m[-1].group(6) == "it/s" else 1 / max(v, 1e-6)
            left = (n - ep + 1) * tot - k
            unit = 1.0 if speed < 0.01 else 1 / speed
            detail = f"Époque {ep} sur {n}, {100 * k // tot} % de l'époque, {speed:.1f} lots/s".replace(".", ",")
            if k == tot:
                detail = f"Époque {ep} sur {n}, vérification du modèle"
            return ((ep - 1) * tot + k) / (n * tot), left * unit / 60 + 1.5 * (n - ep + 1), detail
        m = list(FRCNN.finditer(txt))
        if m:
            ep, k, tot = map(int, m[-1].group(1, 2, 3))
            frac = ((ep - 1) * tot + k) / (5 * tot)
            return frac, minutes * (1 - frac), f"Époque {ep} sur 5, {100 * k // tot} % de l'époque"
    if started is None:
        return 0, minutes, "En cours"
    el = (time.time() - started) / 60
    return min(.95, el / minutes), max(1, minutes - el), "En cours"


def gpu():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        u, w, t = o.split(",")
        return {"load": int(u), "watt": round(float(w)), "temp": int(t)}
    except Exception:
        return None


def alive():
    for p in psutil.process_iter(["name", "cmdline"]):
        if "python" in (p.info["name"] or "").lower() and any("run_all.py" in c for c in p.info["cmdline"] or []):
            return True
    return False


def status():
    run, stalled = alive(), False
    last = {}
    log = (ROOT / "run_all.log").read_text(encoding="utf-8", errors="ignore").split("=== reprise")[-1]
    for h, n, s in re.findall(r"\[(\d\d:\d\d:\d\d)\] (\S+)\s+(à faire|OK|déjà fait|ÉCHEC)", log):
        last[n] = (h, s)
    now, out, done_min, left_min = datetime.now(), [], 0.0, 0.0
    for name, _, proof in STEPS:
        label, minutes = INFO.get(name, (name, 3))
        h, s = last.get(name, (None, None))
        row = {"label": label, "state": "wait", "frac": 0, "detail": "", "map": map50(name)}
        if proof.exists():
            row.update(state="done", frac=1)
            done_min += minutes
        elif s == "à faire" and run:
            t = datetime.combine(now.date(), datetime.strptime(h, "%H:%M:%S").time())
            t -= timedelta(days=1) if t > now else timedelta()
            f, left, d = current(name, minutes, t.timestamp())
            silent = (time.time() - (ROOT / "logs" / f"log_{name}.log").stat().st_mtime) / 60
            if silent > 10 and name.startswith(("h1-", "h3-", "det-")):
                stalled, d = True, f"Aucune activité depuis {silent:.0f} min"
            row.update(state="run", frac=f, detail=d, left=round(left))
            done_min += f * minutes
            left_min += left
        else:
            row["state"] = "fail" if s == "ÉCHEC" else "wait"
            left_min += minutes
        out.append(row)
    total = sum(INFO.get(n, ("", 3))[1] for n, _, _ in STEPS)
    b = psutil.sensors_battery()
    return {"steps": out, "alive": run, "stalled": stalled, "percent": round(100 * done_min / total, 1), "left": round(left_min),
            "end": (now + timedelta(minutes=left_min)).timestamp(), "gpu": gpu(), "ram": psutil.virtual_memory().percent,
            "battery": {"percent": b.percent, "plugged": b.power_plugged} if b else None,
            "deliverables": [{"label": l, "done": any(ROOT.glob(g))} for l, g in DELIVERABLES]}


PAGE = """<!DOCTYPE html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Progression du projet</title><style>
:root{--bg:#fff;--ink:#17202b;--mute:#5b6675;--line:#e3e7ec;--track:#e9edf2;--go:#257de0;--ok:#0b8a63;--bad:#c0322b;--badbg:#fdeceb}
@media(prefers-color-scheme:dark){:root{--bg:#14181e;--ink:#eef1f5;--mute:#a2adbb;--line:#2b323c;--track:#2b323c;--go:#5aa2f0;--ok:#3cc796;--bad:#ff8a80;--badbg:#3a1f1e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:760px;margin:auto;padding:28px 20px 48px}h1{font-size:20px;margin:0 0 16px}h2{font-size:16px;margin:32px 0 4px}
.big{font-size:52px;font-weight:650;line-height:1;font-variant-numeric:tabular-nums}.mute{color:var(--mute)}.top{display:flex;justify-content:space-between;align-items:end;gap:16px;flex-wrap:wrap}
.bar{height:10px;border-radius:5px;background:var(--track);overflow:hidden;margin:14px 0}.bar i{display:block;height:100%;background:var(--go);border-radius:5px}
.alert{background:var(--badbg);color:var(--bad);border-radius:8px;padding:12px 16px;margin:0 0 16px;font-weight:600}
ul{list-style:none;margin:0;padding:0}li{display:grid;grid-template-columns:24px 1fr auto;gap:2px 10px;padding:9px 0;border-bottom:1px solid var(--line)}
li>div{min-width:0}li .bar{height:6px;margin:8px 0 2px}.s-done b{color:var(--ok)}.s-run b{color:var(--go)}.s-fail b{color:var(--bad)}.s-wait{color:var(--mute)}
.r{text-align:right;color:var(--mute);font-variant-numeric:tabular-nums}.s-run .n{font-weight:650}#pc{margin-top:18px}</style>
<main><h1>Détection d'objets routiers : progression</h1><div id="a" role="status"></div>
<div class="top"><div><div class="big" id="p">…</div><div class="mute">des calculs terminés</div></div><div class="r" id="e"></div></div>
<div class="bar"><i id="b" style="width:0"></i></div><div id="pc" class="mute"></div><h2>Calculs</h2><ul id="s"></ul><h2>Livrables, après les calculs</h2><ul id="d"></ul>
<p class="mute" id="u"></p></main><script>
const $=i=>document.getElementById(i),I={done:"✓",run:"▶",wait:"○",fail:"✕"},T={done:"Terminé",run:"En cours",wait:"En attente",fail:"Échec"};
const dur=m=>m<60?m+" min":Math.floor(m/60)+" h "+String(m%60).padStart(2,"0");
const fr=(x,n)=>x.toFixed(n).replace(".",",");
async function go(){try{const d=await(await fetch("status")).json(),A=[];
const over=d.steps.every(s=>s.state=="done");
if(!d.alive&&!over)A.push("Les calculs sont arrêtés. Relancez « python run_all.py » pour les reprendre.");
if(d.stalled)A.push("L'entraînement est bloqué. Relancez « python run_all.py ».");
if(d.battery&&!d.battery.plugged)A.push("PC sur batterie ("+d.battery.percent+" %) : rebranchez le chargeur.");
$("a").innerHTML=A.map(x=>'<div class="alert">'+x+"</div>").join("");
$("p").textContent=fr(d.percent,1)+" %";$("b").style.width=d.percent+"%";
$("e").innerHTML=over?"Calculs terminés":d.alive?"Reste environ "+dur(d.left)+"<br>Fin estimée "+new Date(d.end*1000).toLocaleString("fr-FR",{weekday:"long",hour:"2-digit",minute:"2-digit"}):"";
$("pc").textContent=[d.gpu&&"Carte graphique "+d.gpu.load+" %, "+d.gpu.watt+" W, "+d.gpu.temp+" °C","Mémoire "+Math.round(d.ram)+" %",d.battery&&(d.battery.plugged?"Branché":"Sur batterie")+", "+d.battery.percent+" %"].filter(Boolean).join("  ·  ");
$("s").innerHTML=d.steps.map(s=>`<li class="s-${s.state}"><b>${I[s.state]}</b><div><span class="n">${s.label}</span>${s.state=="run"?`<div class="mute">${s.detail}</div><div class="bar"><i style="width:${100*s.frac}%"></i></div>`:""}</div><div class="r">${T[s.state]}${s.left?"<br>encore "+dur(s.left):""}${s.map!=null?"<br>mAP@0,5 : "+fr(s.map,3):""}</div></li>`).join("");
$("d").innerHTML=d.deliverables.map(s=>{const k=s.done?"done":"wait";return`<li class="s-${k}"><b>${I[k]}</b><div>${s.label}</div><div class="r">${s.done?"Prêt":"À faire"}</div></li>`}).join("");
$("u").textContent="Mis à jour à "+new Date().toLocaleTimeString("fr-FR")+", actualisation automatique toutes les 10 secondes.";
}catch(e){$("a").innerHTML='<div class="alert">La page de suivi ne répond plus. Relancez voir_progression.bat.</div>'}}
go();setInterval(go,10000)</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path not in ("/", "/status"):
            return self.send_error(404)
        body = (json.dumps(status()) if path == "/status" else PAGE).encode()
        self.send_response(200)
        self.send_header("Content-Type", ("application/json" if path == "/status" else "text/html") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    try:
        ThreadingHTTPServer.allow_reuse_address = False      # une seule instance
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        raise SystemExit("La page de suivi tourne déjà : http://127.0.0.1:8765")
    print(f"Suivi : http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()
