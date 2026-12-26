"""Vitesse du système complet (détection + suivi + étage 2) sur vidéo, image par image, sans l'écriture.

    python -m evaluation.system_speed
"""
import json
import time

import cv2
import numpy as np

from config import RAW, RESULTS, WEIGHTS, full_speed
from models.pipeline import TrafficPerception

VIDEOS = {"jour": "b1ceb32e-a106591d", "nuit": "b1cd1e94-26dd524f", "neige": "b1d0a191-2ed2269e"}

if __name__ == "__main__":
    full_speed()
    res = {}
    for det, size in (("yolo26s_bdd_640", 640), ("yolo26s_bdd_1280", 1280)):
        res[det] = {}
        for scene, v in VIDEOS.items():
            tp = TrafficPerception(WEIGHTS / f"{det}.pt", WEIGHTS / "sign_classifier.pt", WEIGHTS / "light_classifier.pt", size)
            cap, ts, objs = cv2.VideoCapture(str(RAW / "videos" / f"{v}.mov")), [], 0
            for _ in range(220):
                im = cap.read()[1]
                t = time.perf_counter()
                objs += len(tp.track(im))
                ts.append(time.perf_counter() - t)
            res[det][scene] = {"fps": float(1 / np.mean(ts[20:])), "p95_ms": float(1000 * np.percentile(ts[20:], 95)), "objets_par_image": objs / 220}
            print(det, scene, res[det][scene], flush=True)
    (RESULTS / "system_speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
