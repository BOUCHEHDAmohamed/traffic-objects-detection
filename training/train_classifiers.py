"""Entraînement de l'étage 2 : `python -m training.train_classifiers signs|lights`."""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import DATA, RESULTS, SEED, WEIGHTS
from models.light_classifier import LightClassifier
from models.sign_classifier import SignClassifier


def augment(x, g):
    """Augmentations sur GPU, sans symétrie horizontale (elle changerait la classe)."""
    n, _, h, w = x.shape
    r = lambda lo, hi: torch.rand(n, device=x.device, generator=g) * (hi - lo) + lo
    a, s = r(-12, 12) * math.pi / 180, r(0.85, 1.2)
    M = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), r(-.1, .1)], 1),
                     torch.stack([s * a.sin(), s * a.cos(), r(-.1, .1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    if torch.rand(1, device=x.device, generator=g) < 0.4:           # panneau lointain : perte de résolution
        k = float(torch.rand(1, device=x.device, generator=g) * 0.6 + 0.25)
        x = F.interpolate(F.interpolate(x, scale_factor=k, mode="area"), size=(h, w), mode="bilinear")
    x = x * r(0.35, 1.5).view(-1, 1, 1, 1)                          # sous / sur-exposition
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r(0.6, 1.4).view(-1, 1, 1, 1) + m
    return (x + torch.randn_like(x) * 0.03 * torch.rand(n, 1, 1, 1, device=x.device)).clamp(0, 1)


def metrics(y, p, names):
    k = range(len(names))
    return {"n": len(y), "accuracy": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0),
            "f1_par_classe": dict(zip(names, f1_score(y, p, average=None, labels=k, zero_division=0).tolist())),
            "confusion": confusion_matrix(y, p, labels=k).tolist()}


def fit(clf, X, y, epochs, bs=256, lr=1e-3, class_weights=None):
    dev = clf.device
    X, y = torch.from_numpy(X).to(dev), torch.from_numpy(y).to(dev)
    g = torch.Generator(dev).manual_seed(SEED)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(clf.model.parameters(), lr=lr, weight_decay=0.02, fused=dev == "cuda")
    steps = epochs * (len(X) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    for ep in range(epochs):
        clf.model.train()
        tot = 0.0
        for idx in torch.randperm(len(X), device=dev, generator=g)[: len(X) // bs * bs].split(bs):
            x = augment(X[idx].permute(0, 3, 1, 2).float() / 255, g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = clf.model(clf.prepare(x))
            loss = F.cross_entropy(out.float(), y[idx], weight=class_weights, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach()
        print(f"  époque {ep + 1}/{epochs} perte {tot / (len(X) // bs):.4f}", flush=True)
    clf.model.eval()


def predict(clf, X, bs=512):
    return np.concatenate([clf.predict_crops(X[i:i + bs]) for i in range(0, len(X), bs)])


def signs(epochs):
    tr, te = np.load(DATA / "gtsrb/train.npz"), np.load(DATA / "gtsrb/test.npz")
    X, y, track = tr["X"], tr["y"], tr["track"]
    t = np.unique(track)
    val = np.isin(track, np.random.default_rng(SEED).choice(t, len(t) // 10, replace=False))
    clf = SignClassifier(pretrained=True)
    fit(clf, X[~val], y[~val], epochs)
    torch.save(clf.model.state_dict(), WEIGHTS / "sign_classifier.pt")
    res = {"modele": clf.arch, "parametres": sum(p.numel() for p in clf.model.parameters()), "pistes": len(t),
           "val": metrics(y[val], predict(clf, X[val]).argmax(1), clf.classes),
           "test": metrics(te["y"], predict(clf, te["X"]).argmax(1), clf.classes)}
    (RESULTS / "sign_classifier.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def lights(epochs):
    tr, te = np.load(DATA / "lights/train.npz"), np.load(DATA / "lights/val.npz")
    y = tr["y"].astype(np.int64)
    clf = LightClassifier(pretrained=True)
    w = torch.tensor((len(y) / np.bincount(y, minlength=3)) ** 0.5, dtype=torch.float32, device=clf.device)
    fit(clf, tr["X"], y, epochs, class_weights=w / w.mean())     # l'orange est très rare
    torch.save(clf.model.state_dict(), WEIGHTS / "light_classifier.pt")
    p, h = predict(clf, te["X"]).argmax(1), te["h"]
    res = {"modele": clf.arch, "parametres": sum(q.numel() for q in clf.model.parameters()),
           "test": metrics(te["y"], p, clf.classes),
           "accuracy_par_hauteur": {n: {"n": int(m.sum()), "accuracy": float((p == te["y"])[m].mean())}
                                    for n, m in (("10-20 px", h < 20), ("20-40 px", (h >= 20) & (h < 40)), ("> 40 px", h >= 40))}}
    (RESULTS / "light_classifier.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("quoi", choices=["signs", "lights"])
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    r = globals()[a.quoi](a.epochs)
    print({k: round(v, 4) for k, v in r["test"].items() if isinstance(v, float)})
