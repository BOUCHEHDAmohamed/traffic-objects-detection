"""Conversion de tous les formats vers YOLO + une annotation COCO commune pour l'évaluation.

    python -m data.convert_to_yolo bdd gtsdb kitti gtsrb lights
    python -m data.convert_to_yolo mtsd       # si MTSD a été téléchargé à la main
"""
import argparse
import io
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import yaml

from config import CLASSES, DATA, LIGHT_STATES, MAPPING, RAW, SIGN_CLASSES

IDX = {c: i for i, c in enumerate(CLASSES)}


# ---------- fonctions communes ----------
def yolo_line(cls, box, w, h):
    """(x1, y1, x2, y2) en pixels -> « cls xc yc w h » normalisé ; None si boîte vide."""
    x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def write_split(out, split, records, names):
    """records : [{file, w, h, objs:[{cls, box, ignore, ...}], **meta}] -> labels YOLO + COCO."""
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for k, r in enumerate(records, 1):
        lines = [yolo_line(o["cls"], o["box"], r["w"], r["h"]) for o in r["objs"] if not o.get("ignore")]
        stem = r["file"].rsplit(".", 1)[0]
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(x for x in lines if x))
        images.append({"id": k, "file_name": r["file"], "width": r["w"], "height": r["h"],
                       **{m: r[m] for m in ("weather", "timeofday", "scene") if m in r}})
        for o in r["objs"]:
            x1, y1, x2, y2 = o["box"]
            bw, bh = x2 - x1, y2 - y1
            if bw < 1 or bh < 1:
                continue
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": o["cls"], "bbox": [x1, y1, bw, bh],
                         "area": bw * bh, "iscrowd": int(o.get("ignore", False)),
                         **{m: o[m] for m in ("occluded", "truncated", "light") if m in o}})
    coco = {"info": {}, "images": images, "annotations": anns,
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    (out / f"{split}.json").write_text(json.dumps(coco))
    print(f"  {out.name}/{split}: {len(images)} images, {len(anns)} objets", flush=True)


def write_yaml(path, root, train, val, names):
    path.write_text(yaml.safe_dump({"path": str(root), "train": train, "val": val,
                                    "names": dict(enumerate(names))}, allow_unicode=True), encoding="utf-8")


def link(src, dst):
    """Lien physique si possible (pas de copie), sinon copie."""
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy(src, dst)


# ---------- BDD100K ----------
def parse_bdd(js, w=1280, h=720):
    m = MAPPING["bdd100k"]
    objs = []
    for o in js["frames"][0]["objects"]:
        if "box2d" not in o or o["category"] not in m:
            continue                         # voies, zones roulables...
        b, at = o["box2d"], o.get("attributes", {})
        objs.append({"cls": IDX[m[o["category"]]], "box": [b["x1"], b["y1"], b["x2"], b["y2"]],
                     "occluded": bool(at.get("occluded")), "truncated": bool(at.get("truncated")),
                     "light": at.get("trafficLightColor", "none")})
    return {"w": w, "h": h, "objs": objs, **js["attributes"]}


def bdd():
    out = DATA / "bdd"
    for split in ("train", "val"):
        recs = []
        for p in sorted((RAW / "bdd/labels" / split).glob("*.json")):
            img = RAW / "bdd/images" / split / f"{p.stem}.jpg"
            if not img.exists():
                continue
            link(img, out / "images" / split / img.name)
            recs.append({"file": img.name, **parse_bdd(json.loads(p.read_text()))})
        write_split(out, split, recs, CLASSES)
        if split == "train":                 # sous-ensemble « jour » pour l'hypothèse H3
            day = [r for r in recs if r["timeofday"] == "daytime" and r["weather"] in ("clear", "partly cloudy", "overcast")]
            (out / "train_day.txt").write_text("\n".join(str(out / "images/train" / r["file"]) for r in day))
            print("  jour + temps sec :", len(day), "images")
    write_yaml(DATA / "bdd.yaml", out, "images/train", "images/val", CLASSES)
    write_yaml(DATA / "bdd_day.yaml", out, "train_day.txt", "images/val", CLASSES)


# ---------- GTSDB (détection, 43 classes de panneaux) ----------
def gtsdb():
    gt = pd.read_csv(RAW / "gtsdb/gt.txt", sep=";", names=["file", "x1", "y1", "x2", "y2", "cls"])
    by = dict(list(gt.groupby("file")))
    for variant, names in (("gtsdb43", SIGN_CLASSES), ("gtsdb1", ["panneau"])):
        out = DATA / variant
        for split, rng in (("train", range(0, 600)), ("val", range(600, 900))):   # découpage officiel
            (out / "images" / split).mkdir(parents=True, exist_ok=True)

            def conv(i):
                jpg = out / "images" / split / f"{i:05d}.jpg"
                if not jpg.exists():
                    twin = DATA / "gtsdb43/images" / split / jpg.name
                    if variant == "gtsdb1" and twin.exists():
                        link(twin, jpg)
                    else:
                        cv2.imwrite(str(jpg), cv2.imread(str(RAW / f"gtsdb/{i:05d}.ppm")), [cv2.IMWRITE_JPEG_QUALITY, 97])
                rows = by.get(f"{i:05d}.ppm")
                objs = [] if rows is None else [
                    {"cls": int(r.cls) if variant == "gtsdb43" else 0,
                     "box": [int(r.x1), int(r.y1), int(r.x2) + 1, int(r.y2) + 1]} for r in rows.itertuples()]
                return {"file": jpg.name, "w": 1360, "h": 800, "objs": objs}
            with ThreadPoolExecutor(6) as ex:
                write_split(out, split, list(ex.map(conv, rng)), names)
        write_yaml(DATA / f"{variant}.yaml", out, "images/train", "images/val", names)


# ---------- KITTI ----------
def parse_kitti(text):
    m, ign = MAPPING["kitti"], MAPPING["kitti_ignore"]
    objs = []
    for ln in text.splitlines():
        f = ln.split()
        if f and (f[0] in m or f[0] in ign):
            objs.append({"cls": IDX[m.get(f[0]) or ign[f[0]]], "box": [float(v) for v in f[4:8]],
                         "ignore": f[0] in ign, "occluded": f[2] in "123", "truncated": float(f[1]) > 0.15})
    return objs


def kitti():
    out, recs = DATA / "kitti", []
    for p in sorted((RAW / "kitti/labels").glob("*.txt")):
        img = RAW / "kitti/images" / f"{p.stem}.png"
        link(img, out / "images/val" / img.name)
        h, w = cv2.imread(str(img)).shape[:2]
        recs.append({"file": img.name, "w": w, "h": h, "objs": parse_kitti(p.read_text())})
    write_split(out, "val", recs, CLASSES)


# ---------- GTSRB (vignettes 64x64, découpage par piste) ----------
def gtsrb(size=64):
    (DATA / "gtsrb").mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        df = pd.read_parquet(RAW / f"gtsrb/{split}.parquet")
        path_col = next(c for c in df if c.lower() == "path")
        cls_col = next(c for c in df if c.lower() == "classid")

        def one(v):
            im = cv2.imdecode(np.frombuffer(v["bytes"], np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        with ThreadPoolExecutor(6) as ex:
            X = np.stack(list(ex.map(one, df[path_col])))
        y = df[cls_col].to_numpy(np.int64)
        # ~30 images successives d'un même panneau = une piste : ne jamais la couper entre train et val.
        # Le parquet a perdu les noms de fichiers : on les relit dans le CSV, de même ordre (vérifié).
        meta = pd.read_csv(RAW / f"gtsrb/{split}.csv")
        for c in ("Width", "Height", "ClassId"):
            if not np.array_equal(meta[c].to_numpy(np.int64), df[c].to_numpy(np.int64)):
                raise ValueError(f"gtsrb/{split} : le CSV et le parquet ne sont pas alignés ({c})")
        track = np.array(["_".join(n.split("/")[-1].split("_")[:2]) if split == "train" else n for n in meta["Path"]])
        np.savez(DATA / f"gtsrb/{split}.npz", X=X, y=y, track=track)
        print(f"  gtsrb/{split}: {X.shape}, {len(set(track))} pistes")


# ---------- vignettes de feux extraites de BDD100K ----------
def lights(size=(32, 64), min_h=10):
    state = {"red": 0, "yellow": 1, "green": 2}
    (DATA / "lights").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        coco = json.loads((DATA / f"bdd/{split}.json").read_text())
        by = {}
        for a in coco["annotations"]:
            if a.get("light") in state and a["bbox"][3] >= min_h and a["bbox"][2] >= 4:
                by.setdefault(a["image_id"], []).append(a)
        files = {i["id"]: i["file_name"] for i in coco["images"]}

        def one(item):
            im = cv2.cvtColor(cv2.imread(str(DATA / "bdd/images" / split / files[item[0]])), cv2.COLOR_BGR2RGB)
            res = []
            for a in item[1]:
                x, y, w, h = a["bbox"]
                c = im[max(int(y), 0): int(y + h) + 1, max(int(x), 0): int(x + w) + 1]
                res.append((cv2.resize(c, size), state[a["light"]], h))
            return res
        with ThreadPoolExecutor(6) as ex:
            rows = [r for rs in ex.map(one, by.items()) for r in rs]
        X, y, h = (np.array(v) for v in zip(*rows))
        np.savez(DATA / f"lights/{split}.npz", X=X, y=y, h=h)
        print(f"  feux/{split}:", dict(zip(LIGHT_STATES, np.bincount(y, minlength=3).tolist())))


# ---------- MTSD ----------
def parse_mtsd(js):
    """Tout panneau -> « traffic sign », giratoires et passages piétons -> familles dédiées."""
    names = CLASSES + ["roundabout", "crosswalk"]
    inf = MAPPING["mtsd_infrastructure"]
    objs = []
    for o in js["objects"]:
        name = next((k for k, pre in inf.items() if any(o["label"].startswith(p) for p in pre)), "traffic sign")
        b = o["bbox"]
        objs.append({"cls": names.index(name), "box": [b["xmin"], b["ymin"], b["xmax"], b["ymax"]],
                     "ignore": o.get("properties", {}).get("dummy", False)})
    return {"w": js["width"], "h": js["height"], "objs": objs}


def mtsd():
    src, out = RAW / "mtsd", DATA / "mtsd"
    names = CLASSES + ["roundabout", "crosswalk"]
    if not src.exists():
        raise SystemExit("MTSD absent : compte Mapillary requis, voir data/download_datasets.py")
    for split in ("train", "val"):
        recs = []
        for i in (src / f"splits/{split}.txt").read_text().split():
            img = next(src.glob(f"images/**/{i}.jpg"), None)
            if img:
                link(img, out / "images" / split / img.name)
                recs.append({"file": img.name, **parse_mtsd(json.loads((src / f"annotations/{i}.json").read_text()))})
        write_split(out, split, recs, names)
    write_yaml(DATA / "mtsd.yaml", out, "images/train", "images/val", names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=["bdd", "gtsdb", "kitti", "gtsrb", "lights", "mtsd"])
    for d in p.parse_args().datasets:
        print("==", d, flush=True)
        globals()[d]()
