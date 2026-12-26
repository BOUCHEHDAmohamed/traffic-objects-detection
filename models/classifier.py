"""Base commune des classifieurs de l'étage 2 (timm)."""
import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class CropClassifier:
    """Recadre, normalise et classe un lot de boîtes d'une image BGR."""
    zoom = 2
    arch, classes, size, pad = None, [], (64, 64), 0.0      # size = (largeur, hauteur)

    def __init__(self, weights=None, device=None, pretrained=False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(self.arch, pretrained=pretrained, num_classes=len(self.classes))
        if weights:
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    def crop(self, frame, box):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * self.pad, (y2 - y1) * self.pad
        x1, y1 = max(int(x1 - px), 0), max(int(y1 - py), 0)
        x2, y2 = min(int(np.ceil(x2 + px)), W), min(int(np.ceil(y2 + py)), H)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((self.size[1], self.size[0], 3), np.uint8)
        return cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], self.size), cv2.COLOR_BGR2RGB)

    def prepare(self, x):
        """Lot RGB (N, 3, H, W) dans [0, 1] -> entrée du réseau : agrandie x`zoom` et normalisée.

        Un réseau de pas 32 ne garderait que 2x2 positions sur 64 px ; agrandir la vignette
        préserve les détails qui distinguent « 30 » de « 80 ».
        """
        x = F.interpolate(x, scale_factor=self.zoom, mode="bilinear", align_corners=False)
        return (x - MEAN.to(x.device)) / STD.to(x.device)

    @torch.inference_mode()
    def predict_crops(self, crops):
        """crops RGB uint8 (N, H, W, 3) -> probabilités (N, K)."""
        x = torch.from_numpy(np.ascontiguousarray(crops)).to(self.device).permute(0, 3, 1, 2).float() / 255
        return self.model(self.prepare(x)).softmax(1).cpu().numpy()

    def __call__(self, frame, boxes):
        if len(boxes) == 0:
            return np.zeros((0, len(self.classes)), np.float32)
        return self.predict_crops(np.stack([self.crop(frame, b) for b in boxes]))
