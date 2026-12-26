"""Pipeline à deux étages : détecteur généraliste puis classifieurs fins."""
import numpy as np

from config import CLASSES, CLASSES_FR, LIGHT_STATES, SIGN_CLASSES
from models.detector import Detector
from models.light_classifier import LightClassifier
from models.sign_classifier import SignClassifier

FR = dict(zip(CLASSES, CLASSES_FR))


class TrafficPerception:
    """Décision finale d'un panneau : argmax_k p_det(panneau|b) * p_cls(k|crop(x, b)).

    Sous `sign_min`, le type reste « panneau » : le classifieur ne connaît que 43 panneaux
    allemands et ne doit pas inventer un type pour un panneau d'un autre pays.
    """

    def __init__(self, detector, sign_weights, light_weights, imgsz=640, conf=0.3, sign_min=0.9, light_min=0.6, every=4):
        self.det = detector if isinstance(detector, Detector) else Detector(detector, imgsz)
        self.signs, self.lights = SignClassifier(sign_weights), LightClassifier(light_weights)
        self.conf, self.sign_min, self.light_min = conf, sign_min, light_min
        self.every, self.frame, self.memory = every, 0, {}      # suivi : étage 2 une image sur `every`, réponse gardée par piste
        names = {} if self.det.frcnn else self.det.model.names
        self.names = [names.get(i, CLASSES[i]) for i in range(len(names) or len(CLASSES))]

    def refine(self, frame, boxes, scores, classes, ids=None):
        phase = None if ids is None else self.frame % self.every
        objs = [{"id": None if ids is None else int(ids[i]), "classe": self.names[int(c)],
                 "label": FR.get(self.names[int(c)], self.names[int(c)]), "score": float(s),
                 "boite": tuple(float(v) for v in b)} for i, (b, s, c) in enumerate(zip(boxes, scores, classes))]
        for keys, clf, names, thr, turn in ((("traffic sign", "panneau"), self.signs, SIGN_CLASSES, self.sign_min, 0),
                                            (("traffic light",), self.lights, LIGHT_STATES, self.light_min, self.every // 2)):
            idx = [i for i, o in enumerate(objs) if o["classe"] in keys]
            if not idx:
                continue
            if phase in (None, turn):
                probs = clf(frame, np.asarray(boxes)[idx])
                if ids is not None:
                    self.memory.update({(clf, objs[i]["id"]): p for i, p in zip(idx, probs)})
            else:
                probs = [self.memory.get((clf, objs[i]["id"])) for i in idx]
            for i, p in zip(idx, probs):
                if p is None:                      # piste apparue depuis le dernier passage de l'étage 2
                    continue
                k = int(p.argmax())
                objs[i]["type_score"] = float(p[k])
                if p[k] >= thr:
                    objs[i].update(type=names[k], score=objs[i]["score"] * float(p[k]),
                                   label=f"feu {names[k]}" if clf is self.lights else names[k])
        self.frame += ids is not None
        return objs

    def __call__(self, frame):
        return self.refine(frame, *self.det.predict(frame, self.conf))

    def track(self, frame):
        """Idem avec identifiants persistants (ByteTrack) ; à appeler image par image."""
        r = self.det.model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.1, imgsz=self.det.imgsz,
                                 device=self.det.device, half=self.det.device == "cuda", verbose=False)[0].boxes
        if r.id is None:
            return []
        s = r.conf.cpu().numpy()
        k = s >= self.conf
        return self.refine(frame, r.xyxy.cpu().numpy()[k], s[k], r.cls.cpu().numpy()[k], r.id.cpu().numpy()[k])
