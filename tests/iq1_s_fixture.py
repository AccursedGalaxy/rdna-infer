"""Generate the test_iq1_s input and expected sums with llama.cpp's gguf-py."""
from pathlib import Path
import sys

import numpy as np
from gguf.quants import IQ1_S


def main(directory):
    directory.mkdir(exist_ok=True)
    blocks = np.random.default_rng(42).integers(0, 256, (768 * 16, 50), dtype=np.uint8)
    blocks[:, :2] = np.array([1.0], dtype="<f2").view("u1")
    weights = IQ1_S.dequantize(blocks).reshape(768, 4096)
    IQ1_S.grid.astype("i1").tofile(directory / "grid")
    blocks.tofile(directory / "blocks")
    x = (np.arange(256) + np.arange(16)[:, None] + np.arange(2)[:, None, None]) % 17 - 8
    expected = x.reshape(2, 4096).astype("f4") @ weights.T
    assert np.isfinite(expected).all()
    expected.tofile(directory / "expected")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
