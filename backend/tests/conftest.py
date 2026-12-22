import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from e2i.core.image import normalise

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _sample(name: str, max_dim: int) -> np.ndarray:
    return normalise(Image.open(SAMPLES / "images" / f"{name}.png"), max_dim=max_dim, align=16).pixels


# one image per validation category
CATEGORY_SAMPLES = {
    "grayscale": "camera",
    "natural_photograph": "coffee",
    "portrait": "astronaut",
    "texture": "brick",
    "geometric": "geometric",
    "smooth_gradient": "gradient",
    "high_frequency": "zone_plate",
}


@pytest.fixture(scope="session")
def manifest():
    return json.loads((SAMPLES / "manifest.json").read_text())


@pytest.fixture(scope="session")
def images64():
    return {cat: _sample(name, 64) for cat, name in CATEGORY_SAMPLES.items()}


@pytest.fixture(scope="session")
def portrait96():
    return _sample("astronaut", 96)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(1234)
