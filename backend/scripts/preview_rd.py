"""Equal-size comparison of the research-preview methods with the 8x8 block DCT.

For each compressive-sensing and sparse-coding setting, the archive is encoded,
serialised, decoded from bytes and scored (scripts share run_experiment with the
app). The DCT reference PSNR at the same archive size is interpolated linearly in
log(bytes) between measured DCT points. When a preview archive is larger than every
measured DCT archive the reference is the largest measured value and the row says
">=" (a lower bound on what the DCT would reach).

    python scripts/preview_rd.py [--sample astronaut] [--size 256]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from e2i.core.cache import NullCache  # noqa: E402
from e2i.core.image import normalise  # noqa: E402
from e2i.pipeline import run_experiment  # noqa: E402

DCT_KEEP = [0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.4]
ROWS = [
    ("Compressive sensing", "compressive_sensing", {"ratio": 0.1}, "10% measurements"),
    ("Compressive sensing", "compressive_sensing", {"ratio": 0.3}, "30% (default)"),
    ("Compressive sensing", "compressive_sensing", {"ratio": 0.5}, "50%"),
    ("Sparse coding", "sparse_dictionary", {"sparsity": 1}, "1 atom per patch"),
    ("Sparse coding", "sparse_dictionary", {"sparsity": 4}, "4 atoms"),
    ("Sparse coding", "sparse_dictionary", {"sparsity": 8}, "8 atoms"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", default="astronaut")
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    im = normalise(Image.open(root / "samples" / "images" / f"{a.sample}.png"), a.size, 8).pixels

    def run(method, params):
        return run_experiment(im, method, params, "rgb", 0, NullCache(), "", measure_memory=False)

    ref = [run("dct", {"keep": k}) for k in DCT_KEEP]
    rb = np.log([r["model_bytes"] for r in ref])
    rp = np.array([r["psnr"] for r in ref])
    print(f"Reference: 8x8 block DCT, keep {DCT_KEEP[0]}..{DCT_KEEP[-1]} ({len(ref)} points). Sample {a.sample}, {a.size} px, RGB, default parameters.\n")
    print("| method | setting | archive bytes | PSNR (dB) | DCT PSNR at same bytes | difference | decode (s) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for name, method, params, label in ROWS:
        r = run(method, params)
        b, p = r["model_bytes"], r["psnr"]
        beyond = np.log(b) > rb.max()
        d = float(np.interp(np.log(b), rb, rp))
        ge, le = ("≥ ", "≤ ") if beyond else ("", "")
        print(f"| {name} | {label} | {b:,} | {p:.2f} | {ge}{d:.2f} | {le}{p - d:+.1f} dB | {r['decode_seconds']:.2f} |")
    dec = np.median([r["decode_seconds"] for r in ref])
    print(f"\nDCT decode time (median): {dec * 1000:.1f} ms. Raw 8-bit image: {im.size:,} bytes.")


if __name__ == "__main__":
    main()
