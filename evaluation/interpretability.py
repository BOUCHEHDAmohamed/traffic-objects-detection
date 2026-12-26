"""Interprétabilité : Grad-CAM (classifieurs) et EigenCAM (détecteur YOLO).

    python -m evaluation.interpretability
"""
import argparse

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA, FIGURES, SIGN_CLASSES, WEIGHTS
from models.sign_classifier import SignClassifier


def gradcam_signs(per_class=(14, 13, 40, 1, 2, 17), n_errors=6):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from training.train_classifiers import predict
    te, clf = np.load(DATA / "gtsrb/test.npz"), SignClassifier(WEIGHTS / "sign_classifier.pt")
    X, y = te["X"], te["y"]
    p = predict(clf, X).argmax(1)
    bright = X.mean((1, 2, 3))
    ok = [int(np.flatnonzero((y == c) & (p == c) & (bright > 70))[0]) for c in per_class]
    bad = np.random.default_rng(0).permutation(np.flatnonzero(p != y))[:n_errors].tolist()
    cam = GradCAM(clf.model, [clf.model.blocks[-1]])
    fig, ax = plt.subplots(4, 6, figsize=(13, 9.2))
    for r, idx in enumerate((ok, bad)):
        for a in ax[2 * r:2 * r + 2].flat:
            a.axis("off")
        for k, i in enumerate(idx):
            x = torch.from_numpy(X[i]).permute(2, 0, 1)[None].float() / 255
            m = cam(clf.prepare(x.to(clf.device)), [ClassifierOutputTarget(int(p[i]))])[0]
            m = cv2.resize(m, X[i].shape[1::-1])
            ax[2 * r, k].imshow(X[i])
            ax[2 * r + 1, k].imshow(show_cam_on_image(X[i].astype(np.float32) / 255, m, use_rgb=True))
            t = SIGN_CLASSES[p[i]] if r == 0 else f"vrai : {SIGN_CLASSES[y[i]]}\nprédit : {SIGN_CLASSES[p[i]]}"
            ax[2 * r, k].set_title(t, fontsize=9, color="#1b7f4d" if r == 0 else "#b3261e")
    fig.tight_layout()
    fig.savefig(FIGURES / "gradcam_signs.png", dpi=150)


def eigencam_detector(name, files):
    """Première composante principale de la carte de caractéristiques la plus fine du neck."""
    from models.detector import Detector
    det = Detector(WEIGHTS / f"{name}.pt", int(next(t for t in name.split("_") if t.isdigit())))
    feats = {}
    net = det.model.model
    layer = net.model[net.model[-1].f[0]]          # entrée P3 (petits objets) de la tête
    h = layer.register_forward_hook(lambda m, i, o: feats.update(x=o.detach().float()))
    fig, ax = plt.subplots(2, len(files), figsize=(5.2 * len(files), 6), squeeze=False)
    for k, f in enumerate(files):
        im = cv2.imread(str(f))
        b, s, c = det.predict(im, 0.3)
        x = feats["x"][0].cpu().numpy()
        C, H, W = x.shape
        y = x.reshape(C, -1)
        y = y - y.mean(1, keepdims=True)           # sans centrage, la 1re composante est la moyenne : carte uniforme
        m = np.linalg.svd(y, full_matrices=False)[2][0].reshape(H, W)
        # le signe d'une composante est arbitraire : on garde celui dont les valeurs extrêmes ressortent
        m = np.clip(m if (m ** 3).mean() > 0 else -m, 0, None)
        ih, iw = im.shape[:2]                      # retire les bandes du letterbox
        r = min(H / ih, W / iw)
        t, l = int(round((H - ih * r) / 2)), int(round((W - iw * r) / 2))
        m = cv2.resize(m[t:H - t or None, l:W - l or None], (iw, ih))
        m = m / np.percentile(m, 99.5)
        heat = cv2.applyColorMap((np.clip(m, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        dr = im.copy()
        for q in b.astype(int):
            cv2.rectangle(dr, q[:2].tolist(), q[2:].tolist(), (80, 220, 60), 2)
        for a, v in zip(ax[:, k], (dr, cv2.addWeighted(im, 0.45, heat, 0.55, 0))):
            a.imshow(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
            a.axis("off")
    h.remove()
    fig.tight_layout()
    fig.savefig(FIGURES / "eigencam_detector.png", dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector", default="yolo26s_bdd_640_weather")
    a = p.parse_args()
    gradcam_signs()
    from evaluation.metrics import load_gt
    from evaluation.robustness import groups
    gt = load_gt()
    G = groups(gt)
    rich = lambda ids: max(ids[:300], key=lambda i: len({x["category_id"] for x in gt.imgToAnns[i]}))
    files = [DATA / "bdd/images/val" / gt.imgs[rich(G[g])]["file_name"] for g in ("jour", "nuit", "pluie")]
    eigencam_detector(a.detector, files)
