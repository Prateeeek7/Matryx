"""Generate the sample experimental dataset (deterministic).

Categories required by the validation plan: grayscale, natural photograph,
portrait, high-frequency texture, geometric, smooth gradient.

Photographs come from the scikit-image ``data`` module (bundled files; see
https://scikit-image.org/docs/stable/api/skimage.data.html for provenance and
licences). Synthetic images are computed here from closed-form expressions.

    python samples/generate_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage import data

OUT = Path(__file__).resolve().parent / "images"


def zone_plate(n=512):
    y, x = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    return 0.5 + 0.5 * np.cos(np.pi * n / 4 * (x**2 + y**2))


def gradient(n=512):
    y, x = np.mgrid[0 : 1 : n * 1j, 0 : 1 : n * 1j]
    r = 0.5 + 0.5 * np.sin(2 * np.pi * (0.6 * x + 0.3 * y))
    g = np.exp(-((x - 0.3) ** 2 + (y - 0.6) ** 2) / 0.08)
    b = 1 - 0.8 * y**1.5
    return np.stack([r, 0.2 + 0.7 * g, b], axis=2)


def geometric(n=512):
    im = Image.new("RGB", (n, n), (236, 233, 226))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 60, 230, 250], fill=(32, 78, 112))
    d.ellipse([260, 40, 470, 250], fill=(200, 92, 52))
    d.polygon([(80, 470), (250, 290), (420, 470)], fill=(64, 128, 96))
    d.ellipse([300, 300, 470, 470], outline=(20, 20, 20), width=14)
    for i in range(6):
        d.line([(20, 290 + 14 * i), (230, 290 + 14 * i)], fill=(30, 30, 30), width=4)
    return np.asarray(im) / 255.0


SAMPLES = [
    ("astronaut", "portrait", "Portrait photograph (NASA, public domain; skimage.data.astronaut)", lambda: data.astronaut() / 255.0),
    ("coffee", "natural_photograph", "Natural photograph (skimage.data.coffee)", lambda: data.coffee() / 255.0),
    ("chelsea", "natural_photograph", "Natural photograph of a cat (skimage.data.chelsea)", lambda: data.chelsea() / 255.0),
    ("camera", "grayscale", "Grayscale photograph (skimage.data.camera)", lambda: data.camera() / 255.0),
    ("brick", "texture", "High-frequency texture, grayscale (skimage.data.brick)", lambda: data.brick() / 255.0),
    ("grass", "texture", "Stochastic texture, grayscale (skimage.data.grass)", lambda: data.grass() / 255.0),
    ("zone_plate", "high_frequency", "Synthetic zone plate cos(pi n/4 r^2): chirped frequencies up to Nyquist", zone_plate),
    ("geometric", "geometric", "Synthetic flat-colour shapes and lines (piecewise constant)", geometric),
    ("gradient", "smooth_gradient", "Synthetic smooth colour field (sinusoid, Gaussian, power ramp)", gradient),
    ("checkerboard", "geometric", "Checkerboard (skimage.data.checkerboard): axis-aligned edges", lambda: data.checkerboard() / 255.0),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, cat, desc, fn in SAMPLES:
        a = np.clip(fn(), 0, 1)
        u = np.rint(a * 255).astype(np.uint8)
        Image.fromarray(u).save(OUT / f"{name}.png")
        manifest.append({"name": name, "category": cat, "description": desc, "file": f"images/{name}.png", "shape": list(u.shape)})
    (OUT.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} samples to {OUT}")


if __name__ == "__main__":
    main()
