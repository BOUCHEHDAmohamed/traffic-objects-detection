"""Exemples des deux étages sur des scènes allemandes de GTSDB : `python -m evaluation.sign_examples`."""
import cv2
import numpy as np

from config import DATA, FIGURES, WEIGHTS
from demo.video_tracking import draw
from evaluation.metrics import load_gt
from models.pipeline import TrafficPerception

if __name__ == "__main__":
    tp = TrafficPerception(WEIGHTS / "yolo26s_gtsdb1_1280.pt", WEIGHTS / "sign_classifier.pt", WEIGHTS / "light_classifier.pt", 1280)
    gt, out, seen = load_gt("gtsdb43"), [], set()
    kinds = lambda i: {a["category_id"] for a in gt.imgToAnns[i]}
    for i in sorted(gt.imgs, key=lambda i: -len(kinds(i))):       # scènes variées, choisies sur la vérité terrain seulement
        if len(kinds(i) - seen) < 2:
            continue
        im = cv2.imread(str(next((DATA / "gtsdb1").rglob(gt.imgs[i]["file_name"]))))
        b = np.array([a["bbox"] for a in gt.imgToAnns[i]])
        x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
        w = max(420, x2 - x1 + 200, 1.6 * (y2 - y1 + 90))
        if w > 640:
            continue
        h = w / 1.6
        x, y = int(np.clip((x1 + x2 - w) / 2, 0, im.shape[1] - w)), int(np.clip((y1 + y2 - h) / 2, 0, im.shape[0] - h))
        objs = tp(im)
        for o in objs:
            o["boite"] = tuple((v - (y if k % 2 else x)) * 560 / w for k, v in enumerate(o["boite"]))
        out.append(draw(cv2.resize(im[y:y + int(h), x:x + int(w)], (560, 350), interpolation=cv2.INTER_CUBIC), objs))
        seen |= kinds(i)
        if len(out) == 4:
            break
    cv2.imwrite(str(FIGURES / "panneaux_gtsdb.jpg"), np.vstack([np.hstack(out[:2]), np.hstack(out[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 92])
