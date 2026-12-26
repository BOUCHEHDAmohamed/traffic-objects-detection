"""Évaluation commune à tous les détecteurs (protocole COCO), AP par taille, rappel, TIDE, FPS.

    python -m evaluation.metrics predict yolo26s_bdd_640 [--dataset bdd] [--imgsz 1280] [--tiled]
    python -m evaluation.metrics score            # recalcule results/detectors.json
    python -m evaluation.metrics speed yolo26s_bdd_640 rtdetr-l_bdd_640 ...
"""
import argparse
import contextlib
import io
import json
import time

import cv2
import numpy as np

from config import CLASSES, DATA, RESULTS, VULNERABLE, WEIGHTS

PRED = RESULTS / "preds"
PRED.mkdir(exist_ok=True)


def load_gt(dataset="bdd", split="val"):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(DATA / dataset / f"{split}.json"))


# ---------- inférence ----------
def predict(name, dataset="bdd", imgsz=None, tiled=False, limit=None, batch=8, transform=None, tag=""):
    from models.detector import Detector
    imgsz = imgsz or int(next(t for t in name.split("_") if t.isdigit()))
    det, gt = Detector(WEIGHTS / f"{name}.pt", imgsz), load_gt(dataset)
    images = list(gt.imgs.values())[:limit]
    rows = []
    for i in range(0, len(images), 1 if tiled else batch):
        part = images[i:i + (1 if tiled else batch)]
        ims = [cv2.imread(str(DATA / dataset / "images/val" / p["file_name"])) for p in part]
        if transform:
            ims = [transform(im, p["id"]) for im, p in zip(ims, part)]
        out = [det.predict_tiled(ims[0])] if tiled else det.predict_batch(ims)
        for p, (b, s, c) in zip(part, out):
            o = np.argsort(-s)[:300]
            rows += [[p["id"], int(c[k]), *(round(float(v), 1) for v in (b[k][0], b[k][1], b[k][2] - b[k][0], b[k][3] - b[k][1])),
                      round(float(s[k]), 4)] for k in o]
    key = f"{name}@{dataset}@{imgsz}" + ("@sahi" if tiled else "") + tag
    np.save(PRED / f"{key}.npy", np.array(rows, np.float32))
    print("prédictions :", key, len(rows), flush=True)
    return key


def load_dt(key):
    return np.load(PRED / f"{key}.npy")


# ---------- COCO ----------
def coco_eval(gt, dt, img_ids=None, cat_ids=None):
    """AP COCO (100 détections max par image) globale, par taille et par classe."""
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        res = gt.loadRes([{"image_id": int(r[0]), "category_id": int(r[1]), "bbox": [float(v) for v in r[2:6]],
                           "score": float(r[6])} for r in dt])
        e = COCOeval(gt, res, "bbox")
        e.params.imgIds = sorted(img_ids if img_ids is not None else gt.getImgIds())
        if cat_ids is not None:
            e.params.catIds = list(cat_ids)
        e.evaluate()
        e.accumulate()
    P = e.eval["precision"]                       # [IoU, rappel, classe, taille, maxDets]
    mean = lambda a: float(a[a > -1].mean()) if (a > -1).any() else None
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    return {"mAP50_95": mean(P[:, :, :, 0, -1]), "mAP50": mean(P[0, :, :, 0, -1]),
            "AP_small": mean(P[:, :, :, 1, -1]), "AP_medium": mean(P[:, :, :, 2, -1]), "AP_large": mean(P[:, :, :, 3, -1]),
            "AP50_par_classe": {names[c]: mean(P[0, :, k, 0, -1]) for k, c in enumerate(e.params.catIds)},
            "AP_par_classe": {names[c]: mean(P[:, :, k, 0, -1]) for k, c in enumerate(e.params.catIds)},
            "AP_small_par_classe": {names[c]: mean(P[:, :, k, 1, -1]) for k, c in enumerate(e.params.catIds)}}


def iou_matrix(a, b):
    """IoU entre boîtes xywh."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum((a[:, 0] + a[:, 2])[:, None], (b[:, 0] + b[:, 2])[None])
    y2 = np.minimum((a[:, 1] + a[:, 3])[:, None], (b[:, 1] + b[:, 3])[None])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum((a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter, 1e-9)


def match(dt, gts, thr=0.5, same_class=True):
    """Association gloutonne par score décroissant. Renvoie l'indice de vérité (ou -1) par détection."""
    order, used, out = np.argsort(-dt[:, 6]), set(), np.full(len(dt), -1)
    if not len(gts) or not len(dt):
        return out
    I = iou_matrix(dt[:, 2:6], [g["bbox"] for g in gts])
    if same_class:
        I = I * (dt[:, 1][:, None] == np.array([g["category_id"] for g in gts])[None])
    for i in order:
        for j in np.argsort(-I[i]):
            if I[i, j] < thr:
                break
            if j not in used:
                used.add(j)
                out[i] = j
                break
    return out


def by_image(dt):
    o = dt[np.argsort(dt[:, 0], kind="stable")]
    ids, start = np.unique(o[:, 0], return_index=True)
    return dict(zip(ids.astype(int), np.split(o, start[1:])))


def recall_analysis(gt, dt, conf=0.25):
    """Rappel au point de fonctionnement : usagers vulnérables, taille, occlusion ; précision globale."""
    D, rows, n_dt, tp = by_image(dt[dt[:, 6] >= conf]), [], 0, 0
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    for i in gt.getImgIds():
        gts = [g for g in gt.imgToAnns[i] if not g["iscrowd"]]
        d = D.get(i, np.zeros((0, 7)))
        m = match(d, gts)
        hit = set(m[m >= 0].tolist())
        n_dt, tp = n_dt + len(d), tp + len(hit)
        rows += [(names[g["category_id"]], g["area"], g.get("occluded", False), j in hit) for j, g in enumerate(gts)]
    c, a, o, h = (np.array(v) for v in zip(*rows))
    r = lambda m: {"rappel": float(h[m].mean()), "n": int(m.sum())} if m.any() else None
    return {"conf": conf, "precision": tp / max(n_dt, 1), "rappel": float(h.mean()),
            "vulnerables": r(np.isin(c, VULNERABLE)), "par_classe": {n: r(c == n) for n in names.values()},
            "petit": r(a < 32 ** 2), "moyen": r((a >= 32 ** 2) & (a < 96 ** 2)), "grand": r(a >= 96 ** 2),
            "occulte": r(o.astype(bool)), "non_occulte": r(~o.astype(bool))}


# ---------- TIDE ----------
def tide(gt, dt, tf=0.5, tb=0.1):
    """Décomposition TIDE (Bolya 2020) : gain d'AP50 obtenu en corrigeant chaque type d'erreur seul."""
    D = by_image(dt)
    cats = gt.getCatIds()
    rec, npos = [], {c: 0 for c in cats}          # rec : (classe, score, type, classe corrigée, clé vérité)
    missed = {c: 0 for c in cats}
    for i in gt.getImgIds():
        gts = [g for g in gt.imgToAnns[i] if not g["iscrowd"]]
        d = D.get(i, np.zeros((0, 7)))[:100]
        for g in gts:
            npos[g["category_id"]] += 1
        m = match(d, gts, tf)
        used, covered = set(m[m >= 0].tolist()), set()
        I = iou_matrix(d[:, 2:6], [g["bbox"] for g in gts])
        gc = np.array([g["category_id"] for g in gts])
        for k, r in enumerate(d):
            c = int(r[1])
            if m[k] >= 0:
                rec.append((c, r[6], "TP", c, None))
                continue
            typ, j = "Fond", -1
            if len(gts):
                same, other = I[k] * (gc == c), I[k] * (gc != c)
                if same.max() >= tf:
                    typ = "Doublon"
                elif same.max() >= tb:
                    typ, j = "Localisation", int(same.argmax())
                elif other.max() >= tf:
                    typ, j = "Classe", int(other.argmax())
                elif other.max() >= tb:
                    typ = "Classe+Loc"
            if j >= 0:
                covered.add(j)
            rec.append((c, r[6], typ, int(gc[j]) if j >= 0 else c, (i, j) if j >= 0 and j not in used else None))
        for j, g in enumerate(gts):
            if j not in used and j not in covered:
                missed[g["category_id"]] += 1

    def ap(fix=None):
        R, taken, n = {c: [] for c in cats}, set(), dict(npos)
        for c, s, t, cc, key in sorted(rec, key=lambda v: -v[1]):
            if t == fix:
                if fix in ("Localisation", "Classe") and key is not None and key not in taken:
                    taken.add(key)
                    R[cc].append(1)
                continue                          # sinon l'erreur est supprimée
            R[c].append(t == "TP")
        if fix == "Manqué":
            n = {c: n[c] - missed[c] for c in cats}
        out = []
        for c in cats:
            if npos[c] == 0:
                continue
            h = np.array(R[c], float)
            if n[c] <= 0 or not len(h):           # plus rien à trouver et aucune fausse alerte : parfait
                out.append(float(n[c] <= 0 and not len(h)))
                continue
            tp = h.cumsum()
            pr = np.maximum.accumulate((tp / np.arange(1, len(h) + 1))[::-1])[::-1]
            k = np.searchsorted(tp / n[c], np.linspace(0, 1, 101))
            out.append(float(np.where(k < len(pr), pr[np.minimum(k, len(pr) - 1)], 0).mean()))
        return float(np.mean(out))
    base = ap()
    return {"AP50": base, "dAP": {t: ap(t) - base for t in
                                  ("Classe", "Localisation", "Classe+Loc", "Doublon", "Fond", "Manqué")}}


# ---------- vitesse ----------
def speed(names, n=60, rounds=3):
    """Latence d'une image de bout en bout (prétraitement + réseau + post-traitement) et du réseau seul.

    Les modèles passent à tour de rôle, `rounds` fois, après une charge soutenue qui réveille la puce : la fréquence
    d'un GPU portable varie du simple au décuple, une mesure unique par modèle n'est pas comparable.
    """
    import torch
    from models.detector import Detector
    ims = [cv2.imread(str(f)) for f in sorted((DATA / "bdd/images/val").glob("*.jpg"))[:n]]
    dets = {k: Detector(WEIGHTS / f"{k}.pt", int(next(t for t in k.split("_") if t.isdigit()))) for k in names}
    e2e, net = {k: [] for k in names}, {k: [] for k in names}
    for _ in range(rounds):
        for k, d in dets.items():
            d.predict(ims[0])
            core = d.model if d.frcnn else d.model.predictor.model
            h, w = d.imgsz * 9 // 16 // 32 * 32 + 32, d.imgsz
            h = d.imgsz if "rtdetr" in k else h    # RT-DETR attend une entrée carrée
            x = torch.rand(1, 3, h, w, device="cuda")
            x = [x[0]] if d.frcnn else x.half()
            t, c = time.perf_counter(), 0
            with torch.inference_mode(), torch.autocast("cuda", enabled=d.frcnn):
                while (el := time.perf_counter() - t) < 4:
                    if el > 2 and not c:
                        t2 = time.perf_counter()
                    core(x)
                    torch.cuda.synchronize()
                    c += el > 2
            net[k].append(1000 * (time.perf_counter() - t2) / c)
            ts = []
            for im in ims:
                t = time.perf_counter()
                d.predict(im)
                torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - t))
            e2e[k].append(float(np.median(ts)))
    return {k: {"latence_ms": float(np.median(e2e[k])), "passages_ms": e2e[k], "fps": float(1000 / np.median(e2e[k])),
                "reseau_ms": float(np.median(net[k])), "reseau_passages_ms": net[k],
                "parametres_M": dets[k].n_params / 1e6} for k in names}


def score_all():
    """Un fichier par jeu de prédictions, pour pouvoir recalculer en parallèle."""
    from concurrent.futures import ProcessPoolExecutor
    keys = sorted(p.stem for p in PRED.glob("*.npy"))
    keys = [k for k in keys if "#" not in k and "@gtsdb" not in k]
    with ProcessPoolExecutor(3) as ex:
        res = dict(zip(keys, ex.map(score_one, keys)))
    (RESULTS / "detectors.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def score_one(key):
    ds = key.split("@")[1]
    gt, dt = load_gt(ds), load_dt(key)
    cats = [CLASSES.index(c) for c in ("person", "rider", "car", "truck", "train")] if ds == "kitti" else None
    return {**coco_eval(gt, dt, cat_ids=cats), "fonctionnement": recall_analysis(gt, dt), "tide": tide(gt, dt) if ds == "bdd" else None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["predict", "score", "speed"])
    p.add_argument("names", nargs="*")
    p.add_argument("--dataset", default="bdd")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--tiled", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.action == "predict":
        for n in a.names:
            predict(n, a.dataset, a.imgsz, a.tiled, a.limit)
    elif a.action == "score":
        for k, v in score_all().items():
            print(f"{k:50s} mAP50 {v['mAP50']:.3f}  mAP50-95 {v['mAP50_95']:.3f}  petits {v['AP_small'] or 0:.3f}")
    else:
        f = RESULTS / "speed.json"
        from config import full_speed
        print("pleine vitesse :", full_speed(), flush=True)
        res = speed(a.names)
        for n, r in res.items():
            print(n, r)
        f.write_text(json.dumps(res, indent=1))
