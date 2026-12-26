"""Robustesse : AP jour / nuit, météo réelle, scène, et brouillard / pluie / nuit synthétiques.

    python -m evaluation.robustness real  yolo26s_bdd_640 yolo26s_bdd_640_weather ...
    python -m evaluation.robustness synth yolo26s_bdd_640 yolo26s_bdd_640_weather
"""
import argparse
import json

import numpy as np

from config import RESULTS
from evaluation.metrics import coco_eval, load_dt, load_gt, predict


def groups(gt):
    im = list(gt.imgs.values())
    f = lambda **k: [i["id"] for i in im if all(i.get(a) in v for a, v in k.items())]
    clear = ("clear", "partly cloudy", "overcast")
    return {"jour": f(timeofday=("daytime",)), "nuit": f(timeofday=("night",)), "aube/crépuscule": f(timeofday=("dawn/dusk",)),
            "jour sec": f(timeofday=("daytime",), weather=clear), "nuit sec": f(timeofday=("night",), weather=clear),
            "temps sec": f(weather=clear), "pluie": f(weather=("rainy",)), "neige": f(weather=("snowy",)), "brouillard": f(weather=("foggy",)),
            "ville": f(scene=("city street",)), "autoroute": f(scene=("highway",)), "résidentiel": f(scene=("residential",)),
            "tunnel": f(scene=("tunnel",))}


def common_classes(gt, ids, min_n=20):
    """Classes assez représentées dans TOUS les groupes comparés (sinon l'AP d'une classe rare fausse l'écart)."""
    n = [np.bincount([a["category_id"] for i in g for a in gt.imgToAnns[i]], minlength=10) for g in ids]
    return [c for c in range(10) if all(k[c] >= min_n for k in n)]


def drop(gt, dt, a, b, cats):
    m = {n: coco_eval(gt, dt, ids, cats)["mAP50"] for n, ids in (("a", a), ("b", b))}
    return {**m, "chute_points": 100 * (m["a"] - m["b"]), "chute_relative": 1 - m["b"] / m["a"]}


def real(keys, boot=100):
    gt = load_gt()
    G = groups(gt)
    cats = common_classes(gt, [G["jour"], G["nuit"]])
    wc = common_classes(gt, [G["temps sec"], G["pluie"]])
    names = [c["name"] for c in gt.dataset["categories"]]
    out = {"classes_jour_nuit": [names[c] for c in cats], "classes_pluie": [names[c] for c in wc],
           "effectifs": {k: len(v) for k, v in G.items()}, "modeles": {}}
    for k in keys:
        dt = load_dt(k)
        out["modeles"][k] = {"groupes": {n: coco_eval(gt, dt, v)["mAP50"] for n, v in G.items() if len(v) >= 50},
                             "jour_nuit": drop(gt, dt, G["jour"], G["nuit"], cats),
                             "sec_pluie": drop(gt, dt, G["temps sec"], G["pluie"], wc)}
        print(k, out["modeles"][k]["jour_nuit"], flush=True)
    return out


def synth(names, n=500):
    """Même contenu avec et sans météo : on dégrade les images de jour par temps sec."""
    import albumentations as A
    import cv2
    from training import weather
    gt = load_gt()
    ids = set(groups(gt)["jour sec"][:n])
    out = {}
    for name in names:
        res = {}
        for cond, tf in (("original", None), ("brouillard", weather.fog(1.0, (0.7, 0.7))), ("pluie", weather.rain()), ("nuit", weather.night())):
            def apply(im, i):
                if tf is None:
                    return im
                comp = A.Compose([tf], seed=i)    # même dégradation pour tous les modèles
                return cv2.cvtColor(comp(image=cv2.cvtColor(im, cv2.COLOR_BGR2RGB))["image"], cv2.COLOR_RGB2BGR)
            gt_ids = sorted(ids)
            key = predict_subset(name, gt, gt_ids, apply, f"#{cond}")
            res[cond] = coco_eval(gt, load_dt(key), gt_ids)["mAP50"]
        out[name] = res
        print(name, res, flush=True)
    return out


def predict_subset(name, gt, ids, transform, tag):
    import evaluation.metrics as M
    full = M.load_gt
    sub = type("G", (), {"imgs": {i: gt.imgs[i] for i in ids}})()
    M.load_gt = lambda *_: sub
    try:
        return predict(name, transform=transform, tag=tag)
    finally:
        M.load_gt = full


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["real", "synth"])
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    r = globals()[a.mode](a.names)
    (RESULTS / f"robustness_{a.mode}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
