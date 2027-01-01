import argparse
import gc
import hashlib
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ecmd import prompts
from lced import KDE, fuse_global_local
from saec import calibrate_evidence

V = Path(__file__).resolve().parent / "vendor"
sys.path[:0] = [str(V), str(V / "hqsam2")]


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class EviMask:
    def __init__(self, resources):
        self.torch = torch
        torch.set_num_threads(2)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        self.resources = resources
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        cp = resources / "checkpoints/sam2.1_hq_hiera_large.pt"
        if (
            sha(cp)
            != "03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05"
        ):
            raise ValueError(cp)
        model = build_sam2(
            "configs/sam2.1/sam2.1_hq_hiera_l.yaml",
            str(cp),
            device="cuda",
            apply_postprocessing=True,
        )
        self.hq = SAM2ImagePredictor(model.eval().requires_grad_(False))
        self.load_retrieval()

    def load_retrieval(self):
        import faiss
        import torchvision.transforms as T

        torch = self.torch
        self.faiss = faiss
        assert hasattr(faiss, "StandardGpuResources")
        from dinov2.hub.backbones import dinov2_vitl14

        cp = self.resources / "checkpoints/dinov2_vitl14_pretrain.pth"
        assert (
            sha(cp)
            == "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"
        )
        self.dino = dinov2_vitl14(pretrained=False)
        state = torch.load(cp, map_location="cpu")
        self.dino.load_state_dict(state.get("model", state), strict=True)
        del state
        gc.collect()
        self.dino.to("cuda").eval().requires_grad_(False)
        self.transform = T.Compose(
            [
                T.Resize((476, 476)),
                T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        self.mem = self.resources / "prototype"
        self.references = (
            (self.mem / "global/global_prototype.txt").read_text().splitlines()
        )
        self.gpu_res = faiss.StandardGpuResources()
        self.global_index = self.index(
            np.load(self.mem / "global/global_prototype.npy").astype(np.float32)
        )

    def index(self, data):
        f = self.faiss
        f.normalize_L2(data)
        index = f.index_cpu_to_gpu(self.gpu_res, 0, f.IndexFlatIP(data.shape[1]))
        index.add(data)
        return index

    def sync(self):
        self.torch.cuda.synchronize()

    def kde(self, x):
        return KDE(
            np.asarray(x).reshape(-1),
            default_thr=0.5,
            minimal_pos=0,
            min_thr=0.2,
            max_thr=0.8,
        )

    def upstream(self, rgb):
        t = time.perf_counter()
        tensor = self.transform(Image.fromarray(rgb)).unsqueeze(0).to("cuda")
        with self.torch.inference_mode():
            feats = self.dino.get_intermediate_layers(tensor, reshape=True)[0]
        self.sync()
        dino = time.perf_counter() - t
        t = time.perf_counter()
        query = (
            feats.permute(2, 3, 1, 0)
            .reshape(1156, 1024, -1)
            .contiguous()
            .squeeze()
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        fnp = feats.detach().cpu().numpy()
        hwd = np.transpose(fnp[0], (1, 2, 0)).astype(np.float32)
        f = self.faiss
        f.normalize_L2(query)
        sim, _ = self.global_index.search(query, 1024)
        g = sim.mean(1)
        g = (g - g.min()) / (g.max() - g.min() + 1e-08)
        selection = (g.reshape(34, 34) > self.kde(g)).astype(np.float32)
        gq = ((fnp * selection).sum((2, 3)) / (selection.sum() + 1e-08)).astype(
            np.float32
        )
        f.normalize_L2(gq)
        _, ix = self.global_index.search(gq, 64)
        local = np.zeros((64 * 1156, 1024), np.float32)
        references = []
        for i, idx in enumerate(ix[0]):
            p = self.mem / "local" / (self.references[idx].replace("/", "-") + ".npy")
            data = np.load(p).astype(np.float32)
            assert data.shape == (1156, 1024)
            local[i * 1156 : (i + 1) * 1156] = data
            references.append(p.name)
        li = self.index(local)
        sim, _ = li.search(query, 1024)
        l = sim.mean(1)
        l = (l - l.min()) / (l.max() - l.min() + 1e-08)
        self.sync()
        retrieval = time.perf_counter() - t
        del local, li, feats, tensor
        return (
            g.reshape(34, 34),
            l.reshape(34, 34),
            hwd,
            {"DINO_seconds": dino, "LCED_retrieval_seconds": retrieval},
            references,
            fnp,
            query,
        )

    def fields(self, g, l, features, shape, weight):
        R = fuse_global_local(g, l, weight, 1.0 - weight)
        tau = self.kde(R)
        e = 1.0 - (R - R.min()) / (R.max() - R.min() + 1e-08)
        t = time.perf_counter()
        ec, d = calibrate_evidence(
            token_features=features.copy(order="K"),
            contextual_environment=R,
            contextual_threshold=tau,
            contextual_foreground=e,
        )
        return (
            {
                "R": R,
                "tau_raw": np.array(tau),
                "E0": e,
                "Ec": ec,
                "image_shape": np.array(shape),
                "foreground_anchors": d["foreground_seed"],
                "background_anchors": d["background_seed"],
                "Y0": d["initial_evidence"],
            },
            time.perf_counter() - t,
        )

    def encode(self, rgb):
        self.sync()
        t = time.perf_counter()
        with self.torch.inference_mode():
            self.hq.set_image(rgb)
        self.sync()
        return time.perf_counter() - t

    def decode(self, prompts, shape):
        self.sync()
        t = time.perf_counter()
        out = np.zeros(shape, np.uint8)
        scores = []
        for box, pts, labs in prompts:
            with (
                self.torch.inference_mode(),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                m, s, l = self.hq.predict(
                    box=box,
                    point_coords=pts,
                    point_labels=labs,
                    mask_input=None,
                    multimask_output=False,
                )
            assert not any(
                ("Skipping the post-processing" in str(w.message) for w in caught)
            )
            assert (
                np.isfinite(l).all()
                and np.isfinite(s).all()
                and (m.shape == (1, *shape))
            )
            out = np.maximum(out, m[0].astype(np.uint8) * 255)
            scores.append(float(s[0]))
        self.sync()
        return (out, time.perf_counter() - t, scores)

    def predict(self, rgb):
        g, l, features, *_ = self.upstream(rgb)
        a, _ = self.fields(g, l, features, rgb.shape[:2], 0.5)
        groups, _ = prompts(a)
        self.encode(rgb)
        return self.decode(groups, rgb.shape[:2])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("resources", "images", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(
        (
            p
            for p in args.images.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        )
    )
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Empty input or duplicate stems")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    from check import verify

    verify(args.resources)
    model = EviMask(args.resources)
    args.output.mkdir(parents=True, exist_ok=False)
    for p in paths:
        Image.fromarray(model.predict(np.array(Image.open(p).convert("RGB")))).save(
            args.output / (p.stem + ".png")
        )
