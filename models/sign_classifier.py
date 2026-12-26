"""Étage 2 : 43 types de panneaux (GTSRB), EfficientNet-B0 (~4 M paramètres)."""
from config import SIGN_CLASSES
from models.classifier import CropClassifier


class SignClassifier(CropClassifier):
    arch, classes, size, pad = "efficientnet_b0", SIGN_CLASSES, (64, 64), 0.10   # GTSRB garde ~10 % de marge
