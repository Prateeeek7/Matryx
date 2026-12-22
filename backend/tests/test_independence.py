"""The reconstruction engine must not be able to see the original image.

1. Static: no module under e2i/reconstruct imports encoders, image I/O, the
   pipeline, the API or the store.
2. Dynamic: a fresh, isolated interpreter that is given only the archive path
   reproduces the in-process reconstruction bit for bit.
"""

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from e2i.pipeline import encode
from e2i.reconstruct.engine import reconstruct_from_bytes

PKG = Path(__file__).resolve().parent.parent / "e2i"
FORBIDDEN = ("e2i.transforms", "e2i.core.image", "e2i.pipeline", "e2i.optimise", "e2i.analysis", "api", "e2i.core.cache")


def _imports(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg = ["e2i", path.parent.name]
                base = pkg[: 2 - node.level + 1] if node.level <= 2 else ["e2i"]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            yield mod
            for a in node.names:  # "from ..core import image" -> e2i.core.image
                yield f"{mod}.{a.name}"


def test_static_import_boundary():
    for f in (PKG / "reconstruct").glob("*.py"):
        for name in _imports(f):
            assert not any(name == b or name.startswith(b + ".") for b in FORBIDDEN), f"{f.name} imports {name}"


def test_shared_core_modules_do_not_touch_images():
    for mod in ("model", "colour", "bases", "geometry", "solvers", "numerics"):
        for name in _imports(PKG / "core" / f"{mod}.py"):
            bad = name.split(".")[0] == "PIL" or name.endswith("core.image") or ".core.image." in name or name.startswith(FORBIDDEN)
            assert not bad, f"core/{mod}.py imports {name}"


@pytest.mark.slow
@pytest.mark.parametrize("method,params", [("wavelet", {"keep": 0.05}), ("curves", {}), ("hybrid", {}), ("compressive_sensing", {"block": 8, "ratio": 0.3})])
def test_fresh_process_reconstruction(tmp_path, portrait96, method, params):
    data = encode(portrait96, "rgb", method, params).to_bytes()
    (tmp_path / "model.e2i.npz").write_bytes(data)
    backend = Path(__file__).resolve().parent.parent
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import numpy as np;"
        "from e2i.reconstruct.engine import reconstruct_from_bytes;"
        "img,_ = reconstruct_from_bytes(open(sys.argv[2],'rb').read());"
        "np.save(sys.argv[3], img);"
        "bad = [m for m in sys.modules if m.startswith(('e2i.transforms','e2i.core.image','e2i.pipeline','api'))];"
        "assert not bad, bad"
    )
    out = tmp_path / "out.npy"
    r = subprocess.run([sys.executable, "-I", "-c", code, str(backend), str(tmp_path / "model.e2i.npz"), str(out)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    here, _ = reconstruct_from_bytes(data)
    assert np.array_equal(np.load(out), here)
