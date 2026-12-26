"""Bonus : Grounding DINO en zero-shot sur un échantillon de BDD100K (et comparaison au même échantillon).

    python -m evaluation.zero_shot --n 200 --compare yolo26s_bdd_640_weather@bdd@640
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image

from config import CLASSES, DATA, RESULTS
from evaluation.metrics import PRED, coco_eval, load_dt, load_gt

PROMPTS = {"pedestrian": "person", "rider": "rider", "car": "car", "truck": "truck", "bus": "bus", "train": "train",
           "motorcycle": "motorcycle", "bicycle": "bicycle", "traffic light": "traffic light", "traffic sign": "traffic sign"}


def main(n, compare):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = "IDEA-Research/grounding-dino-tiny"
    pr, model = AutoProcessor.from_pretrained(mid), AutoModelForZeroShotObjectDetection.from_pretrained(mid).cuda().eval()
    gt = load_gt()
    ids = sorted(gt.imgs)[:n]
    text = " . ".join(PROMPTS) + " ."
    # jetons de chaque expression du texte : score de classe = max sur ses jetons
    enc = pr.tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    spans, pos = [], 0
    for ph in PROMPTS:
        a = text.index(ph, pos)
        pos = a + len(ph)
        spans.append([k for k, (s, e) in enumerate(enc) if e > s and s >= a and e <= pos])
    cls = np.array([CLASSES.index(c) for c in PROMPTS.values()])
    rows = []
    for i in ids:
        im = Image.open(DATA / "bdd/images/val" / gt.imgs[i]["file_name"]).convert("RGB")
        x = pr(images=im, text=text, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.autocast("cuda"):
            o = model(**x)
        prob = o.logits[0].float().sigmoid().cpu().numpy()
        S = np.stack([prob[:, t].max(1) for t in spans], 1)
        b = o.pred_boxes[0].float().cpu().numpy() * np.array([im.width, im.height] * 2)
        b[:, :2] -= b[:, 2:] / 2
        k = S.argmax(1)
        for q in np.argsort(-S.max(1))[:100]:
            rows.append([i, cls[k[q]], *b[q], S[q, k[q]]])
    dt = np.array(rows, np.float32)
    np.save(PRED / "groundingdino#zeroshot.npy", dt)
    res = {"n": len(ids), "grounding_dino": coco_eval(gt, dt, ids), "reference": {compare: coco_eval(gt, load_dt(compare), ids)}}
    (RESULTS / "zero_shot.json").write_text(json.dumps(res, indent=1))
    print("Grounding DINO mAP50", res["grounding_dino"]["mAP50"], "| affiné", res["reference"][compare]["mAP50"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--compare", default="yolo26s_bdd_640_weather@bdd@640")
    a = p.parse_args()
    main(a.n, a.compare)
