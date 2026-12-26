"""Entraînement de l'étage 1.

    python -m training.train_detector yolo26s                    # baseline 2
    python -m training.train_detector yolo26s --weather          # proposition
    python -m training.train_detector rtdetr-l                   # baseline 3
    python -m training.train_detector fasterrcnn                 # baseline 1
    python -m training.train_detector yolo26s --imgsz 1280 --init yolo26s_bdd_640   # petits objets
    python -m training.train_detector yolo26s --data bdd_day [--weather]      # hypothèse H3
    python -m training.train_detector yolo26s --data gtsdb43|gtsdb1 --imgsz 1280   # hypothèse H1
"""
import argparse
import json
import math
import shutil
import time

import torch

from config import DATA, RESULTS, ROOT, SEED, WEIGHTS

# (époques, lot) par défaut, calibrés pour 8 Go de mémoire GPU
DEFAULTS = {("yolo26s", 640): (15, 16), ("yolo26s", 1280): (4, 4), ("rtdetr-l", 640): (8, 6),
            ("fasterrcnn", 640): (5, 6)}


def train_ultralytics(a, name):
    from ultralytics import RTDETR, YOLO
    d = ROOT / "runs" / name
    last, cls = d / "weights/last.pt", RTDETR if "rtdetr" in a.model else YOLO
    if last.exists() and "epoch" in (ck := torch.load(last, map_location="cpu", weights_only=False)) and ck["epoch"] >= 0:
        print(f"reprise de {name} après l'époque {ck['epoch'] + 1}", flush=True)
        cls(str(last)).train(resume=True)
        return export(d, name)
    model = cls(str(WEIGHTS / f"{a.init}.pt") if a.init else f"{a.model}.pt")
    extra = {}
    if "rtdetr" in a.model:
        extra.update(optimizer="AdamW", lr0=1e-4, lrf=0.1, warmup_epochs=1, mosaic=0.0)
    if a.data.startswith("gtsdb"):          # un panneau « tourner à gauche » retourné change de classe
        extra.update(fliplr=0.0, close_mosaic=10)
    else:
        extra.update(close_mosaic=0 if "rtdetr" in a.model else 4)
    if a.weather:
        from training.weather import weather_transforms
        extra["augmentations"] = weather_transforms()
    model.train(data=str(DATA / f"{a.data}.yaml"), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, seed=SEED,
                workers=a.workers, project=str(ROOT / "runs"), name=name, exist_ok=True, plots=False,
                fraction=a.fraction, val=not a.no_val, **extra)
    export(d, name)


def export(d, name):
    # dernière époque (poids EMA) : le jeu de validation sert de test, on n'y choisit donc pas l'époque
    shutil.copy(d / "weights/last.pt", WEIGHTS / f"{name}.pt")
    shutil.copy(d / "results.csv", RESULTS / f"curve_{name}.csv")


class CocoDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, fraction=1.0):
        js = json.loads((root / f"{split}.json").read_text())
        self.dir, self.images = root / "images" / split, js["images"]
        self.images = self.images[: int(len(self.images) * fraction)]
        self.anns = {}
        for x in js["annotations"]:
            self.anns.setdefault(x["image_id"], []).append(x)
        self.n = len(js["categories"])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import cv2
        im = self.images[i]
        x = torch.from_numpy(cv2.cvtColor(cv2.imread(str(self.dir / im["file_name"])), cv2.COLOR_BGR2RGB))
        an = self.anns.get(im["id"], [])
        b = torch.tensor([a["bbox"] for a in an], dtype=torch.float32).reshape(-1, 4)
        b[:, 2:] += b[:, :2]
        if torch.rand(1) < 0.5:
            x = x.flip(1)
            b[:, [0, 2]] = im["width"] - b[:, [2, 0]]
        return x, {"boxes": b, "labels": torch.tensor([a["category_id"] + 1 for a in an], dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch))


def train_fasterrcnn(a, name):
    from models.detector import build_fasterrcnn
    torch.manual_seed(SEED)
    ds = CocoDataset(DATA / a.data, "train", a.fraction)
    dl = torch.utils.data.DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                                     persistent_workers=a.workers > 0, drop_last=True)
    model = build_fasterrcnn(ds.n, a.imgsz).cuda()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0025 * a.batch / 2,
                          momentum=0.9, weight_decay=1e-4)
    total, warm = a.epochs * len(dl), min(500, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / total))))
    scaler, log, start = torch.amp.GradScaler(), ["epoch,time,loss"], 1
    state = ROOT / "runs" / f"{name}_state.pt"       # reprise après interruption
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); log, start = ck["log"], ck["epoch"] + 1
        print(f"reprise de {name} à l'époque {start}", flush=True)
    t0 = time.time()
    for ep in range(start, a.epochs + 1):
        model.train()
        run = 0.0
        for k, (x, t) in enumerate(dl, 1):
            x = [i.cuda(non_blocking=True).permute(2, 0, 1).float() / 255 for i in x]
            t = [{n: v.cuda(non_blocking=True) for n, v in d.items()} for d in t]
            with torch.autocast("cuda"):
                loss = sum(model(x, t).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            if k % 200 == 0:
                print(f"ép {ep} {k}/{len(dl)} perte {run / k:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        log.append(f"{ep},{time.time() - t0:.0f},{run / len(dl):.4f}")
        state.parent.mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "log": log, "epoch": ep}, state)
    torch.save({"model": model.state_dict(), "num_classes": ds.n}, WEIGHTS / f"{name}.pt")
    (RESULTS / f"curve_{name}.csv").write_text("\n".join(log))


def run_name(model, data, imgsz, weather):
    return "_".join([model, data, str(imgsz)] + (["weather"] if weather else []))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=["yolo26s", "yolo26n", "yolo26m", "rtdetr-l", "fasterrcnn"])
    p.add_argument("--data", default="bdd")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--weather", action="store_true", help="augmentations nuit / pluie / brouillard / neige")
    p.add_argument("--no-val", action="store_true")
    p.add_argument("--init", help="poids de départ dans weights/ (sinon COCO)")
    p.add_argument("--name")
    a = p.parse_args()
    e, b = DEFAULTS.get((a.model, a.imgsz), (20, 8))
    a.epochs, a.batch = a.epochs or e, a.batch or b
    name = a.name or run_name(a.model, a.data, a.imgsz, a.weather)
    (train_fasterrcnn if a.model == "fasterrcnn" else train_ultralytics)(a, name)
    print("TERMINÉ", name)
