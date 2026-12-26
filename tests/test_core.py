"""Tests rapides, sans GPU ni dataset : `pytest -q`."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, SIGN_CLASSES
from data.convert_to_yolo import parse_bdd, parse_kitti, parse_mtsd, write_split, yolo_line


def test_yolo_line():
    assert yolo_line(2, (10, 20, 30, 60), 100, 200) == "2 0.200000 0.200000 0.200000 0.200000"
    assert yolo_line(0, (-10, 0, 10, 10), 100, 100).split()[1] == "0.050000"     # tronqué au bord
    assert yolo_line(0, (5, 5, 5, 9), 100, 100) is None


def test_classes():
    assert len(CLASSES) == 10 and len(SIGN_CLASSES) == 43
    assert [SIGN_CLASSES[i] for i in (13, 14, 17, 40)] == ["Cédez le passage", "Stop", "Sens interdit", "Giratoire"]


def test_parse_bdd():
    js = {"attributes": {"weather": "clear", "timeofday": "night", "scene": "highway"}, "frames": [{"objects": [
        {"category": "traffic light", "box2d": dict(x1=1, y1=2, x2=11, y2=32), "attributes": {"trafficLightColor": "red", "occluded": True}},
        {"category": "motor", "box2d": dict(x1=1, y1=2, x2=11, y2=32)}, {"category": "lane/road curb", "poly2d": []}]}]}
    r = parse_bdd(js)
    assert [CLASSES[o["cls"]] for o in r["objs"]] == ["traffic light", "motorcycle"]
    assert r["timeofday"] == "night" and r["objs"][0]["light"] == "red" and r["objs"][0]["occluded"]


def test_parse_kitti():
    o = parse_kitti("Car 0.00 0 1.0 10 20 50 60 1 1 1 0 0 0 0\nVan 0.5 2 1.0 0 0 9 9 1 1 1 0 0 0 0\nDontCare -1 -1 -10 0 0 9 9 -1 -1 -1 0 0 0 0")
    assert [CLASSES[x["cls"]] for x in o] == ["car", "car"] and [x["ignore"] for x in o] == [False, True]


def test_parse_mtsd():
    b = dict(xmin=0, ymin=0, xmax=9, ymax=9)
    r = parse_mtsd({"width": 100, "height": 100, "objects": [{"label": "regulatory--roundabout--g1", "bbox": b},
                    {"label": "regulatory--stop--g1", "bbox": b}, {"label": "warning--pedestrians-crossing--g4", "bbox": b}]})
    assert [o["cls"] for o in r["objs"]] == [10, 9, 11]


@pytest.fixture
def toy(tmp_path):
    from pycocotools.coco import COCO
    recs = [{"file": f"{k}.jpg", "w": 200, "h": 200, "objs": [
        {"cls": 0, "box": [10, 10, 50, 90], "occluded": False}, {"cls": 2, "box": [100, 100, 180, 160], "occluded": True}]} for k in range(3)]
    write_split(tmp_path, "val", recs, CLASSES)
    assert (tmp_path / "labels/val/0.txt").read_text().count("\n") == 1
    return COCO(str(tmp_path / "val.json"))


def dets(gt, f=lambda a: a):
    return np.array([f([a["image_id"], a["category_id"], *a["bbox"], 0.9]) for a in gt.dataset["annotations"]], np.float32)


def test_metrics_perfect(toy):
    from evaluation.metrics import coco_eval, recall_analysis, tide
    d = dets(toy)
    e, r, t = coco_eval(toy, d), recall_analysis(toy, d), tide(toy, d)
    assert e["mAP50"] == pytest.approx(1, abs=1e-6) and r["rappel"] == 1 and r["precision"] == 1
    assert t["AP50"] == pytest.approx(1) and all(abs(v) < 1e-9 for v in t["dAP"].values())


@pytest.mark.parametrize("err,change", [
    ("Classe", lambda r: [r[0], 9 if r[1] == 0 else r[1], *r[2:]]),
    ("Localisation", lambda r: [*r[:2], r[2] + (25 if r[1] == 0 else 0), *r[3:]]),
    ("Fond", None), ("Manqué", None), ("Doublon", None)])
def test_tide_attribution(toy, err, change):
    from evaluation.metrics import tide
    d = dets(toy, change) if change else dets(toy)
    if err == "Fond":
        d = np.vstack([d, [[1, 0, 150, 5, 20, 20, 0.95]]])
    if err == "Doublon":
        x = d[:1].copy(); x[0, 6] = 0.89
        d[1:, 6] = 0.5
        d = np.vstack([d, x])
    if err == "Manqué":
        d = d[d[:, 1] == 2]
    t = tide(toy, d.astype(np.float32))["dAP"]
    assert max(t, key=t.get) == err and t[err] > 0


def test_night_darkens():
    pytest.importorskip("albumentations")
    from training.weather import fog, night, rain
    im = np.full((64, 64, 3), 128, np.uint8)
    out = night()(image=im)["image"]
    assert out.dtype == np.uint8 and out.shape == im.shape and out.mean() < 80
    for t in (fog(), rain()):
        assert t(image=im)["image"].shape == im.shape


def test_counter():
    from demo.video_tracking import TrackCounter
    c = TrackCounter(30, min_hits=3)
    for k in range(4):
        objs = [{"id": 1, "classe": "car", "boite": (k * 10, 0, k * 10 + 5, 5)}] + ([{"id": 2, "classe": "bus", "boite": (0, 0, 1, 1)}] if k == 0 else [])
        o = c.update(objs)[0]
    assert dict(c.totals) == {"car": 1} and o["vitesse_px_s"] == pytest.approx(300)
