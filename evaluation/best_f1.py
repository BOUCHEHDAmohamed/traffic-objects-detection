"""Seuil de confiance qui maximise le F1 de chaque détecteur (micro, IoU 0,5) : `python -m evaluation.best_f1`.

Un seuil commun de 0,25 n'est pas équitable : RT-DETR et YOLO ne calibrent pas leurs scores de la même façon.
"""
import json
from concurrent.futures import ProcessPoolExecutor

from config import RESULTS
from evaluation.metrics import load_dt, load_gt, recall_analysis

KEYS = ["yolo26s_bdd_640@bdd@640", "yolo26s_bdd_640_weather@bdd@640", "rtdetr-l_bdd_640@bdd@640",
        "fasterrcnn_bdd_640@bdd@640", "yolo26s_bdd_1280@bdd@1280"]


def one(k):
    gt, dt, rows = load_gt(), load_dt(k), []
    for c in (.15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .7):
        r = recall_analysis(gt, dt, c)
        p, q = r["precision"], r["rappel"]
        rows.append({"seuil": c, "precision": p, "rappel": q, "f1": 2 * p * q / (p + q), "vulnerables": r["vulnerables"]["rappel"]})
    return k, {"meilleur": max(rows, key=lambda x: x["f1"]), "courbe": rows}


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(one, KEYS))
    (RESULTS / "best_f1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, {a: round(b, 3) for a, b in v["meilleur"].items()})
