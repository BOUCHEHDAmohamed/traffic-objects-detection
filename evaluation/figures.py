"""Figures du rapport, à partir des JSON de results/ : `python -m evaluation.figures`."""
import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CLASSES, CLASSES_FR, FIGURES, LIGHT_STATES, RESULTS

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})
# modèle -> (nom affiché, couleur) ; la couleur suit le modèle dans toutes les figures
MODELS = {"fasterrcnn_bdd_640@bdd@640": ("Faster R-CNN", YELLOW), "yolo26s_bdd_640@bdd@640": ("YOLO26-s", BLUE),
          "rtdetr-l_bdd_640@bdd@640": ("RT-DETR-L", ORANGE), "yolo26s_bdd_640_weather@bdd@640": ("YOLO26-s + météo", AQUA)}


def load(n):
    p = RESULTS / f"{n}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fr(v, n=1):
    return f"{v:.{n}f}".replace(".", ",")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=170, facecolor="white")
    plt.close(fig)


def grouped(ax, cats, series, ylabel, labels=True):
    """series : {nom: (valeurs en %, couleur)}"""
    n, w = len(series), 0.8 / len(series)
    for k, (name, (v, c)) in enumerate(series.items()):
        x = np.arange(len(cats)) + (k - (n - 1) / 2) * w
        v = [np.nan if q is None else q for q in v]
        ax.bar(x, v, w * 0.9, color=c, label=name)
        if labels:
            for a, b in zip(x, v):
                if b == b:
                    ax.text(a, b + 0.6, fr(b, 0), ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    if n > 1:
        ax.legend(ncols=n, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=10, columnspacing=1.2, handlelength=1)


def detectors(D):
    S = {k: v for k, v in MODELS.items() if k in D}
    pc = lambda v: None if v is None else 100 * v
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped(ax, ["Petits (< 32² px)", "Moyens", "Grands (> 96² px)"],
            {n: ([pc(D[k][t]) for t in ("AP_small", "AP_medium", "AP_large")], c) for k, (n, c) in S.items()}, "AP@[.5:.95] (%)")
    save(fig, "ap_par_taille")
    fig, ax = plt.subplots(figsize=(12, 4.2))
    grouped(ax, CLASSES_FR, {n: ([pc(D[k]["AP50_par_classe"][c]) for c in CLASSES], c2) for k, (n, c2) in S.items()}, "AP@0,5 (%)", labels=False)
    save(fig, "ap_par_classe")
    sp = load("speed")
    if sp:
        fig, ax = plt.subplots(figsize=(7, 4))
        P = {k: v for k, v in S.items() if "weather" not in k} | {"yolo26s_bdd_1280@bdd@1280": ("YOLO26-s en 1280 px", BLUE)}
        for k, (n, c) in P.items():
            m = k.split("@")[0]
            if m in sp and k in D:
                x, y = sp[m]["fps"], 100 * D[k]["mAP50"]
                ax.scatter(x, y, s=110, color=c, zorder=3)
                ax.annotate(f"{n}\n{fr(sp[m]['parametres_M'])} M param.", (x, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=10)
        ax.axvline(30, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.set_xlim(0, 90)
        ax.set_ylim(35, 60)
        ax.text(29, 35.5, "objectif : 30 images/s", ha="right", color=INK2, fontsize=9)
        ax.set_xlabel("Images par seconde (détecteur seul, bout en bout, RTX 4060 portable)")
        ax.set_ylabel("mAP@0,5 (%)")
        save(fig, "vitesse_precision")


def tide_fig(D):
    types = ["Manqué", "Fond", "Classe", "Localisation", "Classe+Loc", "Doublon"]
    S = {n: ([100 * D[k]["tide"]["dAP"][t] for t in types], c) for k, (n, c) in MODELS.items() if k in D and "météo" not in n}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    grouped(ax, types, S, "Gain d'AP50 si corrigé (points)", labels=False)
    save(fig, "tide")


def small_objects(D):
    rows = [("yolo26s_bdd_640@bdd@640", "640 px"), ("yolo26s_bdd_640@bdd@640@sahi", "640 px\n+ tuiles SAHI"),
            ("yolo26s_bdd_640@bdd@1280", "640 px,\ninférence 1280"), ("yolo26s_bdd_1280@bdd@1280", "entraîné\nen 1280 px")]
    rows = [r for r in rows if r[0] in D]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    grouped(ax, [r[1] for r in rows], {"AP petits objets": ([100 * D[r[0]]["AP_small"] for r in rows], BLUE),
                                       "mAP@[.5:.95]": ([100 * D[r[0]]["mAP50_95"] for r in rows], ORANGE)}, "%")
    save(fig, "petits_objets")


def h1():
    r = load("h1_two_stage")
    if not r:
        return
    a, b, n = r["unique"]["f1_par_classe"], r["deux_etages"]["f1_par_classe"], r["n_train_par_classe"]
    o = sorted(a, key=lambda c: n[c])
    fig, ax = plt.subplots(figsize=(8, 9))
    for y, c in enumerate(o):
        ax.plot([100 * a[c], 100 * b[c]], [y, y], color=GRID, lw=2, zorder=1)
    ax.scatter([100 * a[c] for c in o], range(len(o)), color=ORANGE, s=55, label="Détecteur unique (43 classes)", zorder=2)
    ax.scatter([100 * b[c] for c in o], range(len(o)), color=BLUE, s=55, label="Deux étages", zorder=3)
    ax.set_yticks(range(len(o)), [f"{c}  ({n[c]})" for c in o], fontsize=9)
    ax.set_xlabel("F1 (%) — entre parenthèses : exemples d'entraînement dans GTSDB")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "h1_par_classe")


def robustness():
    r, s = load("robustness_real"), load("robustness_synth")
    if r:
        cond = ["jour", "aube/crépuscule", "nuit", "temps sec", "pluie", "neige"]
        S = {n: ([100 * r["modeles"][k]["groupes"][c] for c in cond], c2) for k, (n, c2) in MODELS.items() if k in r["modeles"]}
        fig, ax = plt.subplots(figsize=(11, 4))
        grouped(ax, [f"{c}\n({r['effectifs'][c]} images)" for c in cond], S, "mAP@0,5 (%)", labels=False)
        save(fig, "conditions_reelles")
    if s:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        cond = ["original", "brouillard", "pluie", "nuit"]
        grouped(ax, cond, {("Avec" if "weather" in k else "Sans") + " augmentation météo": ([100 * v[c] for c in cond], AQUA if "weather" in k else BLUE)
                           for k, v in s.items()}, "mAP@0,5 (%)")
        save(fig, "meteo_synthetique")


def h3():
    r = load("robustness_real")
    if not r:
        return
    M = r["modeles"]
    rows = [("Entraîné de jour\nsur temps sec", "yolo26s_bdd_day_640", "yolo26s_bdd_day_640_weather"),
            ("Entraîné sur\ntoutes conditions", "yolo26s_bdd_640", "yolo26s_bdd_640_weather")]
    v = lambda n: M[f"{n}@bdd@640"]["jour_nuit"]["chute_points"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    grouped(ax, [q[0] for q in rows], {"Sans augmentation météo": ([v(q[1]) for q in rows], BLUE), "Avec": ([v(q[2]) for q in rows], AQUA)},
            "Chute de mAP@0,5 du jour à la nuit (points)", labels=False)
    for x, (_, a, b) in enumerate(rows):
        for dx, n in ((-0.2, a), (0.2, b)):
            ax.text(x + dx, v(n) + 0.25, fr(v(n)), ha="center", fontsize=10, color=INK2)
    save(fig, "h3_jour_nuit")


def curves():
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, (n, c) in MODELS.items():
        p = RESULTS / f"curve_{k.split('@')[0]}.csv"
        if p.exists():
            rows = [{a.strip(): b for a, b in q.items()} for q in csv.DictReader(p.open())]
            if "metrics/mAP50(B)" in rows[0]:
                ax.plot([int(q["epoch"]) for q in rows], [100 * float(q["metrics/mAP50(B)"]) for q in rows], color=c, lw=2, label=n)
    ax.set_xlabel("Époque")
    ax.set_ylabel("mAP@0,5 de validation (%)")
    ax.legend()
    save(fig, "courbes")


def confusion_lights():
    r = load("light_classifier")
    if not r:
        return
    M = np.array(r["test"]["confusion"], float)
    N = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(N, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{fr(100 * N[i, j])} %\n({int(M[i, j])})", ha="center", va="center", color="white" if N[i, j] > 0.5 else INK)
    ax.set_xticks(range(3), LIGHT_STATES)
    ax.set_yticks(range(3), LIGHT_STATES)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.grid(False)
    save(fig, "confusion_feux")


def dataset():
    js = json.loads((RESULTS.parent / "datasets/processed/bdd/train.json").read_text())
    n = np.bincount([a["category_id"] for a in js["annotations"]], minlength=10)
    small = np.bincount([a["category_id"] for a in js["annotations"] if a["area"] < 1024], minlength=10)
    o = np.argsort(n)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(range(10), n[o], 0.6, color=BLUE)
    ax.set_xscale("log")
    for k, i in enumerate(o):
        ax.text(n[i] * 1.1, k, f"{n[i]:,}".replace(",", " ") + f"  ({100 * small[i] / max(n[i], 1):.0f} % petits)", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(10), [CLASSES_FR[i] for i in o])
    ax.set_xlim(right=n.max() * 9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Objets annotés (échelle logarithmique)")
    save(fig, "desequilibre")
    (RESULTS / "dataset.json").write_text(json.dumps({"images": len(js["images"]), "objets": int(n.sum()), "par_classe": dict(zip(CLASSES, n.tolist())),
                                                     "part_petits": dict(zip(CLASSES, (small / np.maximum(n, 1)).tolist()))}, indent=1))


def architecture():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

    def box(x, y, w, h, t, sub, c):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2 + 1.7, t, ha="center", va="center", weight="bold", fontsize=11)
        ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=9, color="#444444")

    def arrow(*pts):
        ax.plot(*zip(*pts[:-1]), color=INK2, lw=1.4) if len(pts) > 2 else None
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4, shrinkA=0, shrinkB=0))
    box(0, 12, 15, 12, "Image", "caméra 1280 × 720", "#eceff3")
    box(20, 12, 20, 12, "Étage 1 : détecteur", "10 super-classes", "#cce3fd")
    box(49, 25, 25, 10, "Classifieur de panneaux", "43 types", "#fde3b0")
    box(49, 13, 25, 10, "Classifieur de feux", "rouge, orange, vert", "#fde3b0")
    box(49, 1, 25, 10, "Véhicules et usagers", "sortie directe", "#eceff3")
    box(82, 12, 18, 12, "Suivi et sortie", "identifiants, comptage", "#cdeee2")
    arrow((15, 18), (20, 18))
    for y in (30, 18, 6):
        arrow((40, 18), (44.5, 18), (44.5, y), (49, y)) if y != 18 else arrow((40, 18), (49, 18))
        arrow((74, y), (78, y), (78, 18), (82, 18)) if y != 18 else arrow((74, 18), (82, 18))
    save(fig, "architecture")


if __name__ == "__main__":
    D = load("detectors")
    if D:
        detectors(D); tide_fig(D); small_objects(D)
    h1(); robustness(); h3(); curves(); confusion_lights(); dataset(); architecture()
    print("figures :", sorted(p.name for p in FIGURES.glob("*.png")))
