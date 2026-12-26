"""Reproduit toutes les expériences dans l'ordre ; les étapes déjà terminées sont sautées.

    python run_all.py --list          # affiche les étapes
    python run_all.py                 # tout
    python run_all.py --only det      # étapes dont le nom contient « det »
"""
import argparse
import subprocess
import sys
import time

import psutil

from config import FIGURES, RESULTS, ROOT, WEIGHTS

T, E = "-m training.train_detector ", "-m evaluation."
W = lambda n: WEIGHTS / f"{n}.pt"
P = lambda k: RESULTS / "preds" / f"{k}.npy"
STEPS = [   # (nom, commande, fichier attestant que l'étape est faite)
    ("cls-signs", "-m training.train_classifiers signs", W("sign_classifier")),
    ("cls-lights", "-m training.train_classifiers lights", W("light_classifier")),
    ("h1-unique", T + "yolo26s --data gtsdb43 --imgsz 1280 --epochs 50 --batch 4", W("yolo26s_gtsdb43_1280")),
    ("h1-etage1", T + "yolo26s --data gtsdb1 --imgsz 1280 --epochs 50 --batch 4", W("yolo26s_gtsdb1_1280")),
    ("det-yolo", T + "yolo26s", W("yolo26s_bdd_640")),
    ("det-yolo-meteo", T + "yolo26s --weather", W("yolo26s_bdd_640_weather")),
    ("det-rtdetr", T + "rtdetr-l", W("rtdetr-l_bdd_640")),
    ("det-frcnn", T + "fasterrcnn", W("fasterrcnn_bdd_640")),
    ("h3-jour", T + "yolo26s --data bdd_day --no-val", W("yolo26s_bdd_day_640")),
    ("h3-jour-meteo", T + "yolo26s --data bdd_day --weather --no-val", W("yolo26s_bdd_day_640_weather")),
    ("det-yolo-1280", T + "yolo26s --imgsz 1280 --init yolo26s_bdd_640", W("yolo26s_bdd_1280")),
    # --- évaluation ---
    *[(f"eval-{n}", f"{E}metrics predict {n}", P(f"{n}@bdd@{n.split('_')[2]}"))
      for n in ("yolo26s_bdd_640", "yolo26s_bdd_640_weather", "rtdetr-l_bdd_640", "fasterrcnn_bdd_640", "yolo26s_bdd_1280")],
    *[(f"eval-{n}", f"{E}metrics predict {n}", P(f"{n}@bdd@640")) for n in ("yolo26s_bdd_day_640", "yolo26s_bdd_day_640_weather")],
    ("eval-1280", E + "metrics predict yolo26s_bdd_640 --imgsz 1280", P("yolo26s_bdd_640@bdd@1280")),
    ("eval-sahi", E + "metrics predict yolo26s_bdd_640 --tiled", P("yolo26s_bdd_640@bdd@640@sahi")),
    *[(f"eval-kitti-{n}", f"{E}metrics predict {n} --dataset kitti", P(f"{n}@kitti@640"))
      for n in ("yolo26s_bdd_640", "yolo26s_bdd_640_weather", "rtdetr-l_bdd_640", "fasterrcnn_bdd_640")],
    ("eval-score", E + "metrics score", RESULTS / "detectors.json"),
    ("eval-vitesse", E + "metrics speed yolo26s_bdd_640 rtdetr-l_bdd_640 fasterrcnn_bdd_640 yolo26s_bdd_1280", RESULTS / "speed.json"),
    ("eval-f1", E + "best_f1", RESULTS / "best_f1.json"),
    ("eval-systeme", E + "system_speed", RESULTS / "system_speed.json"),
    ("eval-h1", E + "two_stage", RESULTS / "h1_two_stage.json"),
    ("eval-reel", E + "robustness real " + " ".join(f"{n}@bdd@640" for n in (
        "yolo26s_bdd_640", "yolo26s_bdd_640_weather", "rtdetr-l_bdd_640", "fasterrcnn_bdd_640",
        "yolo26s_bdd_day_640", "yolo26s_bdd_day_640_weather")), RESULTS / "robustness_real.json"),
    ("eval-synth", E + "robustness synth yolo26s_bdd_640 yolo26s_bdd_640_weather", RESULTS / "robustness_synth.json"),
    ("eval-zero-shot", E + "zero_shot", RESULTS / "zero_shot.json"),
    ("eval-cam", E + "interpretability", FIGURES / "eigencam_detector.png"),
    ("eval-figures", E + "figures", FIGURES / "ap_par_taille.png"),
]

STALL_MIN, TRIES = 15, 3      # un entraînement muet depuis 15 min est tué puis repris à sa dernière époque


def run_step(name, cmd):
    (ROOT / "logs").mkdir(exist_ok=True)
    training = name.startswith(("det-", "h1-", "h3-"))
    log = ROOT / "logs" / f"log_{name}.log"
    for attempt in range(TRIES if training else 1):
        with log.open("a" if attempt else "w", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, *cmd.split()], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(2)
                if training and time.time() - log.stat().st_mtime > STALL_MIN * 60:
                    kill_tree(p.pid)
                    p.wait()
        if p.returncode == 0:
            return True, log
        time.sleep(10)
    return False, log


def kill_tree(pid):
    parent = psutil.Process(pid)
    for q in [*parent.children(recursive=True), parent]:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    for name, cmd, done in STEPS:
        if a.only not in name:
            continue
        print(f"[{time.strftime('%H:%M:%S')}] {name:16s} {'déjà fait' if done.exists() else 'à faire'}", flush=True)
        if a.list or done.exists():
            continue
        ok, log = run_step(name, cmd)
        print(f"[{time.strftime('%H:%M:%S')}] {name:16s} {'OK' if ok else 'ÉCHEC, voir ' + log.name}", flush=True)
