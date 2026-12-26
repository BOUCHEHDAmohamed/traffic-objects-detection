"""Interface unique pour les trois détecteurs comparés : YOLO26, RT-DETR et Faster R-CNN."""
import cv2
import numpy as np
import torch

from config import CLASSES


def build_fasterrcnn(num_classes=len(CLASSES), imgsz=640, pretrained=True):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
                                weights_backbone=None, min_size=imgsz, max_size=imgsz)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
    return m


class Detector:
    """predict(image BGR) -> (boîtes xyxy, scores, classes) en coordonnées de l'image d'origine."""

    def __init__(self, weights, imgsz=640, device=None):
        self.imgsz, self.weights = imgsz, str(weights)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.frcnn = "fasterrcnn" in self.weights
        if self.frcnn:
            ck = torch.load(weights, map_location="cpu", weights_only=True)
            self.model = build_fasterrcnn(ck["num_classes"], imgsz, pretrained=False)
            self.model.load_state_dict(ck["model"])
            self.model.to(self.device).eval()
            self.model.roi_heads.score_thresh = 0.001
        else:
            from ultralytics import RTDETR, YOLO
            self.model = (RTDETR if "rtdetr" in self.weights else YOLO)(self.weights)

    @property
    def n_params(self):
        return sum(p.numel() for p in (self.model if self.frcnn else self.model.model).parameters())

    @torch.inference_mode()
    def predict_batch(self, images, conf=0.001, max_det=300):
        if self.frcnn:
            x = [torch.from_numpy(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)).to(self.device).permute(2, 0, 1).float() / 255
                 for i in images]
            with torch.autocast("cuda", enabled=self.device == "cuda"):
                res = self.model(x)
            out = []
            for r in res:
                k = r["scores"] >= conf
                out.append((r["boxes"][k].float().cpu().numpy(), r["scores"][k].float().cpu().numpy(),
                            (r["labels"][k] - 1).cpu().numpy()))
            return out
        res = self.model.predict(images, imgsz=self.imgsz, conf=conf, max_det=max_det, device=self.device,
                                 half=self.device == "cuda", verbose=False)
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
                for r in res]

    def predict(self, image, conf=0.25):
        return self.predict_batch([image], conf)[0]

    def predict_tiled(self, image, conf=0.001, tile=640, overlap=0.2):
        """SAHI : inférence sur tuiles + image entière, fusion par suppression des doublons."""
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        if not hasattr(self, "_sahi"):
            self._sahi = AutoDetectionModel.from_pretrained("ultralytics", model=self.model, image_size=self.imgsz,
                                                            confidence_threshold=conf, device=self.device)
        r = get_sliced_prediction(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self._sahi, tile, tile, overlap, overlap,
                                  postprocess_type="NMS", postprocess_match_metric="IOU",
                                  postprocess_match_threshold=0.6, verbose=0).object_prediction_list
        return (np.array([o.bbox.to_xyxy() for o in r], np.float32).reshape(-1, 4),
                np.array([o.score.value for o in r], np.float32), np.array([o.category.id for o in r], int))
