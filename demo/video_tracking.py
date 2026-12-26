"""Démo vidéo : détection, reconnaissance fine, suivi ByteTrack et comptage.

    python -m demo.video_tracking entree.mov sortie.mp4 [--max-seconds 30]
    python -m demo.video_tracking 0 sortie.mp4            # webcam
"""
import argparse
import json
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CLASSES, WEIGHTS, full_speed
from models.pipeline import FR, TrafficPerception

COLORS = {"person": (229, 57, 53), "rider": (255, 112, 67), "traffic sign": (255, 179, 0), "traffic light": (120, 200, 80)}
STATE = {"feu rouge": (230, 40, 40), "feu orange": (255, 150, 0), "feu vert": (40, 200, 90)}
VEHICLE = (66, 150, 245)


def font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


F, FB = font(15), font(18)


def draw(frame, objs, panel=None):
    """Annote une image BGR (PIL, car OpenCV n'affiche pas les accents)."""
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im, "RGBA")
    for o in objs:
        c = STATE.get(o["label"]) or COLORS.get(o["classe"], VEHICLE if o["classe"] in CLASSES else COLORS["traffic sign"])
        x1, y1, x2, y2 = o["boite"]
        d.rectangle((x1, y1, x2, y2), outline=c, width=2)
        t = o["label"] + (f" #{o['id']}" if o["id"] is not None else "")
        w = d.textlength(t, font=F)
        ty = y1 - 19 if y1 > 19 else y2
        d.rectangle((x1, ty, x1 + w + 6, ty + 19), fill=c + (215,))
        d.text((x1 + 3, ty + 1), t, font=F, fill="white" if sum(c) < 480 else "black")
    if panel:
        d.rectangle((10, 10, 250, 22 + 23 * len(panel)), fill=(15, 20, 30, 185))
        for k, t in enumerate(panel):
            d.text((20, 16 + 23 * k), t, font=FB, fill="white")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


class TrackCounter:
    """Compte chaque identifiant une fois, après `min_hits` images (filtre les fausses pistes).

    La classe et le type affichés sont le vote majoritaire de la piste : l'étiquette ne clignote pas.
    La vitesse est apparente (pixels/s) : sans calibration de la caméra, des km/h seraient inventés.
    """

    def __init__(self, fps, min_hits=8):
        self.fps, self.min_hits = fps, min_hits
        self.cls, self.typ = defaultdict(Counter), defaultdict(lambda: deque(maxlen=15))
        self.pos = defaultdict(lambda: deque(maxlen=max(int(fps // 2), 2)))

    def update(self, objs):
        for o in objs:
            i = o["id"]
            self.cls[i][o["classe"]] += 1
            self.typ[i].append(o.get("type"))
            x1, y1, x2, y2 = o["boite"]
            self.pos[i].append(((x1 + x2) / 2, (y1 + y2) / 2))
            p = self.pos[i]
            o["vitesse_px_s"] = float(np.hypot(p[-1][0] - p[0][0], p[-1][1] - p[0][1]) * self.fps / max(len(p) - 1, 1))
            best, n = Counter(self.typ[i]).most_common(1)[0]
            o["label"] = FR.get(o["classe"], o["classe"]) if best is None else (f"feu {best}" if o["classe"] == "traffic light" else best)
        return objs

    @property
    def totals(self):
        return Counter(c.most_common(1)[0][0] for c in self.cls.values() if sum(c.values()) >= self.min_hits)


class Writer:
    """MP4 H.264 lisible partout (ffmpeg fourni par imageio-ffmpeg), sinon encodeur d'OpenCV."""

    def __init__(self, dst, fps, w, h):
        try:
            import imageio_ffmpeg
            self.w = imageio_ffmpeg.write_frames(str(dst), (w, h), pix_fmt_in="bgr24", fps=fps, codec="libx264", macro_block_size=2,
                                                 quality=None, output_params=["-crf", "25", "-preset", "veryfast", "-movflags", "+faststart"])
            self.w.send(None)
            self.write, self.release = lambda f: self.w.send(np.ascontiguousarray(f)), self.w.close
        except ImportError:
            self.w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.write, self.release = self.w.write, self.w.release


def run(src, dst, tp, max_seconds=None, show_panel=True):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))
    if not cap.isOpened():
        raise SystemExit(f"vidéo illisible : {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    out = Writer(dst, fps, W, H)
    cnt, n, spent = TrackCounter(fps), 0, []
    while True:
        ok, frame = cap.read()
        if not ok or (max_seconds and n >= max_seconds * fps):
            break
        t = time.perf_counter()
        objs = cnt.update(tp.track(frame))
        spent.append(time.perf_counter() - t)
        panel = [f"{1 / np.median(spent[-30:]):.0f} images/s"] + [f"{FR.get(c, c)} : {k}" for c, k in cnt.totals.most_common()]
        out.write(draw(frame, objs, panel if show_panel else None))
        n += 1
    cap.release()
    out.release()
    return {"images": n, "fps_video": fps, "fps_traitement": float(1 / np.median(spent)), "comptage": dict(cnt.totals)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("entree")
    p.add_argument("sortie")
    p.add_argument("--detector", default="yolo26s_bdd_1280")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--max-seconds", type=float)
    a = p.parse_args()
    full_speed()
    tp = TrafficPerception(WEIGHTS / f"{a.detector}.pt", WEIGHTS / "sign_classifier.pt", WEIGHTS / "light_classifier.pt", a.imgsz, a.conf)
    print(json.dumps(run(a.entree, a.sortie, tp, a.max_seconds), ensure_ascii=False))
