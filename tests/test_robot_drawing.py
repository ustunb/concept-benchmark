"""The robot images are drawn as in the paper (and on the Hugging Face Hub).

pero 0.32 changed how robots are drawn; this test catches any such change.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from concept_benchmark.robots import DatasetGenerator

# sha256 of the RGBA pixels of the paper's 32 px color robots
PAPER_PIXELS = {
    0: "6516c80a659db802",
    3: "4f05277a3b1b90a6",
    1234: "e1abb20f205fc828",
    12031: "d1bf57b5a2056215",
    30000: "52631a8e654007a8",
    30719: "bd135e70f8f0b557",
}


@pytest.fixture(scope="module")
def image_dir() -> Path:
    return Path(DatasetGenerator(seed=1014).generate().meta["image_dir"])


@pytest.mark.parametrize("index", sorted(PAPER_PIXELS))
def test_robot_is_drawn_as_in_the_paper(image_dir, index):
    pixels = np.asarray(Image.open(image_dir / f"robot_{index:03d}.png"))
    assert hashlib.sha256(pixels.tobytes()).hexdigest()[:16] == PAPER_PIXELS[index]
