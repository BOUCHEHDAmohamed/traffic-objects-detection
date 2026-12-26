"""Hypothèse H1 : deux étages contre détecteur unique, F1 macro sur les 43 panneaux (test GTSDB).

    python -m evaluation.two_stage

Les deux détecteurs ont la même architecture, la même résolution et les mêmes 600 images
d'entraînement ; seul le second étage voit en plus GTSRB (c'est l'intérêt de l'approche).
"""
import json

import cv2
import numpy as np

from config import DATA, RESULTS, SIGN_CLASSES, WEIGHTS
from evaluation.metrics import by_image, coco_eval, load_dt, load_gt, match, predict
from models.sign_classifier import SignClassifier

IMGSZ = 1280


def classify_boxes(gt, dt):
    """Remplace la classe « panneau » par le type prédit ; score = p_det * p_cls."""
    clf, D, out = SignClassifier(WEIGHTS / "sign_classifier.pt"), by_image(dt), []
    for i, d in D.items():
        im = cv2.imread(str(DATA / "gtsdb43/images/val" / gt.imgs[i]["file_name"]))
        p = clf(im, np.c_[d[:, 2:4], d[:, 2:4] + d[:, 4:6]])
        r = d.copy()
        r[:, 1], r[:, 6] = p.argmax(1), d[:, 6] * p.max(1)
        out.append(r)
    return np.concatenate(out)


def counts(gt, dt, conf):
    """Matrices (image, classe) de TP, FP, FN."""
    ids, D = sorted(gt.imgs), by_image(dt[dt[:, 6] >= conf])
    T = np.zeros((3, len(ids), 43))
    for n, i in enumerate(ids):
        gts, d = gt.imgToAnns[i], D.get(i, np.zeros((0, 7)))
        m = match(d, gts)
        for k, j in enumerate(m):
            T[0 if j >= 0 else 1, n, int(d[k, 1])] += 1
        for j, g in enumerate(gts):
            if j not in m:
                T[2, n, g["category_id"]] += 1
    return T


def f1(T, present):
    tp, fp, fn = T.sum(1)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1))[present]


def leakage(gt, thr=0.97):
    """Part des panneaux de test GTSDB dont une vue quasi identique existe dans GTSRB-train."""
    tr = np.load(DATA / "gtsrb/train.npz")
    g = lambda X: np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (24, 24)).ravel() for x in X]).astype(np.float32)
    norm = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) * a.shape[1] ** 0.5 + 1e-6)
    clf, crops, y = SignClassifier(), [], []
    for i in gt.imgs:
        im = cv2.imread(str(DATA / "gtsdb43/images/val" / gt.imgs[i]["file_name"]))
        for a in gt.imgToAnns[i]:
            x, yy, w, h = a["bbox"]
            crops.append(clf.crop(im, (x, yy, x + w, yy + h)))
            y.append(a["category_id"])
    A, B, y = norm(g(crops)), norm(g(tr["X"])), np.array(y)
    best = np.array([(B[tr["y"] == c] @ a).max() for a, c in zip(A, y)])
    p = SignClassifier(WEIGHTS / "sign_classifier.pt").predict_crops(np.stack(crops))
    ok = p.argmax(1) == y
    sel = best < thr
    return {"n": len(y), "seuil": thr, "quasi_doublons": float((~sel).mean()), "correlation_mediane": float(np.median(best)),
            "accuracy_boites_reelles": float(ok.mean()), "accuracy_hors_doublons": float(ok[sel].mean()) if sel.any() else None}


def main(conf=0.25, boot=2000):
    gt = load_gt("gtsdb43")
    single = load_dt(predict(f"yolo26s_gtsdb43_{IMGSZ}", "gtsdb43"))
    raw = load_dt(predict(f"yolo26s_gtsdb1_{IMGSZ}", "gtsdb1"))
    two = classify_boxes(gt, raw)
    present = np.array([any(a["category_id"] == c for a in gt.dataset["annotations"]) for c in range(43)])
    ntr = np.bincount([a["category_id"] for a in load_gt("gtsdb43", "train").dataset["annotations"]], minlength=43)
    res, C = {"conf": conf, "classes_evaluees": int(present.sum()), "panneaux_test": len(gt.dataset["annotations"])}, {}
    for n, d in (("unique", single), ("deux_etages", two)):
        C[n] = counts(gt, d, conf)
        grid = {c: float(f1(counts(gt, d, c), present).mean()) for c in (0.1, 0.15, 0.25, 0.35, 0.5)}
        e = coco_eval(gt, d)
        res[n] = {"f1_macro": float(f1(C[n], present).mean()), "f1_macro_par_seuil": grid, "mAP50": e["mAP50"],
                  "mAP50_95": e["mAP50_95"], "f1_par_classe": dict(zip(np.array(SIGN_CLASSES)[present].tolist(), f1(C[n], present).tolist()))}
    res["n_train_par_classe"] = dict(zip(np.array(SIGN_CLASSES)[present].tolist(), ntr[present].tolist()))
    # rappel « un panneau est là », tous types confondus : les deux détecteurs sont-ils de même force ?
    g1 = load_gt("gtsdb1")
    s1 = single.copy()
    s1[:, 1] = 0
    res["AP50_agnostique"] = {"unique": coco_eval(g1, s1)["mAP50"], "deux_etages": coco_eval(g1, raw)["mAP50"]}
    # intervalle de confiance : rééchantillonnage des images de test
    rng, n = np.random.default_rng(0), len(gt.imgs)
    diff = [f1(C["deux_etages"][:, k], present).mean() - f1(C["unique"][:, k], present).mean()
            for k in (rng.integers(0, n, n) for _ in range(boot))]
    res["gain_points"] = 100 * (res["deux_etages"]["f1_macro"] - res["unique"]["f1_macro"])
    res["gain_ic95"] = [100 * float(v) for v in np.percentile(diff, [2.5, 97.5])]
    res["fuite"] = leakage(gt)
    (RESULTS / "h1_two_stage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if not isinstance(v, dict)}, res["fuite"], res["AP50_agnostique"])


if __name__ == "__main__":
    main()
