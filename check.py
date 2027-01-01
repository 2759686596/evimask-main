"""Check evidence maps, prompts and optional model resources."""

import argparse
import json
from pathlib import Path

import numpy as np

from ecmd import prompts
from infer import EviMask, V, sha


def verify(root):
    manifest = json.loads((V.parent / "memory.json").read_text())
    bank = root / "prototype"
    for name in ("global", "reference_index"):
        entry = manifest[name]
        p = bank / entry["file"]
        if sha(p) != entry["sha256"]:
            raise ValueError(p)
    names = (bank / manifest["reference_index"]["file"]).read_text().splitlines()
    for name in names:
        p = bank / "local" / (name.replace("/", "-") + ".npy")
        x = np.load(p, mmap_mode="r")
        if x.shape != (1156, 1024) or x.dtype != np.float32:
            raise ValueError(p)
    for name, digest in [
        (
            "dinov2_vitl14_pretrain.pth",
            "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
        ),
        (
            "sam2.1_hq_hiera_large.pt",
            "03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05",
        ),
    ]:
        p = root / "checkpoints" / name
        if sha(p) != digest:
            raise ValueError(p)
    print("Resources passed")


def test():
    rng = np.random.default_rng(42)
    g, l = rng.random((2, 34, 34), dtype=np.float32)
    x = rng.random((34, 34, 1024), dtype=np.float32)
    a, _ = EviMask.fields(EviMask.__new__(EviMask), g, l, x, (320, 400), 0.5)
    np.testing.assert_array_equal(a["R"], 0.5 * g + 0.5 * l)
    assert np.isfinite(a["Ec"]).all() and a["Ec"].shape == (34, 34)
    groups, m = prompts(a)
    assert m.shape == (34, 34) and 1 <= len(groups) <= 30
    for box, points, labels in groups:
        assert box.shape == (4,)
        if points is not None:
            assert (
                len(points) == len(labels)
                and sum(labels == 1) <= 8
                and sum(labels == 0) <= 4
            )
    a["R"].fill(1)
    a["E0"].fill(0)
    a["Ec"].fill(0)
    groups, m = prompts(a)
    assert not m.any() and len(groups) == 1 and groups[0][1:] == (None, None)
    np.testing.assert_array_equal(groups[0][0], [0, 0, 1, 1])
    print("CPU contracts passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resources", type=Path)
    args = parser.parse_args()
    test()
    if args.resources:
        verify(args.resources)
