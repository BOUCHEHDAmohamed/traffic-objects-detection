"""Augmentations météo / nuit (Albumentations) appliquées pendant l'entraînement."""
import albumentations as A
import cv2
import numpy as np


class Night(A.ImageOnlyTransform):
    """Nuit simulée : image assombrie, zones claires préservées (phares, feux), bruit de capteur."""

    def get_params(self):
        r = self.py_random
        return {"k": r.uniform(0.18, 0.45), "gamma": r.uniform(1.1, 1.6), "glow": r.uniform(0.2, 0.7),
                "sigma": r.uniform(0.005, 0.03), "seed": r.randrange(2**31)}

    def apply(self, img, k, gamma, glow, sigma, seed, **_):
        u = np.arange(256, dtype=np.float32) / 255
        dark = cv2.LUT(img, (255 * k * u ** gamma).astype(np.float32))
        keep = cv2.LUT(img.max(2), np.clip((u - 0.85) / 0.15, 0, 1) * glow)      # phares, feux, ciel vif
        y = dark + keep[..., None] * (img - dark)
        return add_noise(y, 255 * sigma, seed)

    def get_transform_init_args_names(self):
        return ()


class Fog(A.ImageOnlyTransform):
    """Brouillard : voile clair plus dense à l'horizon (loin) qu'au premier plan, contraste réduit."""

    def __init__(self, density=(0.35, 0.8), p=0.5):
        super().__init__(p=p)
        self.density = density

    def get_params(self):
        r = self.py_random
        return {"d": r.uniform(*self.density), "horizon": r.uniform(0.35, 0.55), "tone": r.uniform(170, 225), "seed": r.randrange(2**31)}

    def apply(self, img, d, horizon, tone, seed, **_):
        h, w = img.shape[:2]
        v = np.linspace(0, 1, h, dtype=np.float32)
        a = np.where(v < horizon, 1.0, np.exp(-2.2 * (v - horizon) / (1 - horizon))).astype(np.float32)[:, None]
        n = np.random.default_rng(seed).uniform(0.8, 1.1, (4, 6)).astype(np.float32)
        a = np.clip(d * a * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC), 0, 0.95)[..., None]
        x = cv2.GaussianBlur(img, (0, 0), 0.6 + d).astype(np.float32)
        return (x + a * (tone - x)).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("density",)


def add_noise(y, sigma, seed):
    """Bruit gaussien tiré d'une petite tuile répétée (bien plus rapide que pixel par pixel)."""
    h, w = y.shape[:2]
    t = np.random.default_rng(seed).normal(0, sigma, (256, 256, 3)).astype(np.float32)
    return np.clip(y + np.tile(t, (h // 256 + 1, w // 256 + 1, 1))[:h, :w], 0, 255).astype(np.uint8)


def fog(p=1.0, density=(0.35, 0.8)):
    return Fog(density=density, p=p)


def rain(p=1.0):
    return A.RandomRain(slant_range=(-10, 10), drop_length=12, drop_width=1, blur_value=3,
                        brightness_coefficient=0.8, p=p)


def night(p=1.0):
    return Night(p=p)


def weather_transforms(p=0.5):
    """Une condition au plus par image ; la nuit est la plus fréquente car c'est l'écart le plus fort."""
    return [A.OneOf([night(p=0.5), rain(p=0.2), fog(p=0.2),
                     A.RandomSnow(p=0.1), A.RandomBrightnessContrast(0.4, 0.3, p=0.2)], p=p)]
