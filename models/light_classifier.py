"""Étage 2 : état des feux (rouge / orange / vert), MobileNetV3-Small sur vignettes 32x64."""
from config import LIGHT_STATES
from models.classifier import CropClassifier


class LightClassifier(CropClassifier):
    arch, classes, size, pad = "mobilenetv3_small_100", LIGHT_STATES, (32, 64), 0.0
