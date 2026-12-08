"""Generate reproducible relative-depth maps from the official model and pinned local VAE."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/independent-evaluation-20261203/depthfm"
REPO = ROOT / "sources/repositories/depth-fm"
CHECKPOINT = ROOT / "sources/checkpoints/depthfm-v1.ckpt"
VAE = ROOT.parent / "temp/depthfm-vae/vae"
SPLITS = ROOT / "sources/datasets/nyuv2/splits.mat"
DATA = SPLITS.with_name("nyu_depth_v2_labeled.mat")
OLD = ROOT / "outputs/part3/development-20261111/input_manifest.json"
sys.path.insert(0, str(REPO))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rgb_inputs(cohort):
    if cohort == "nyu":
        official = loadmat(SPLITS)
        train = sorted((official["trainNdxs"].ravel() - 1).tolist())
        test = set((official["testNdxs"].ravel() - 1).tolist())
        manifest = json.loads(OLD.read_text(encoding="utf-8-sig"))
        assert train == sorted(manifest["development_ids"]) and len(train) == 795
        assert 0 in test and len(test) == 654 and test.isdisjoint(train)
        with h5py.File(DATA) as data:
            for i in train:
                yield f"{i:04d}", data["images"][i].transpose(2, 1, 0)
    elif cohort == "ibims":
        import io
        import zipfile
        folder = ROOT / "sources/datasets/ibims1-vga"
        with zipfile.ZipFile(folder / "ibims1_core_mat.zip") as archive:
            files = {Path(n).stem: n for n in archive.namelist() if n.endswith(".mat")}
            names = (folder / "imagelist.txt").read_text().split()
            assert set(files) == set(names) and len(names) == 100
            for name in names:
                data = loadmat(io.BytesIO(archive.read(files[name])), simplify_cells=True)["data"]
                yield name, data["rgb"]
    elif cohort == "stereo":
        sys.path.insert(0, str(ROOT / "tools/research_pilots_20261127"))
        from stereo_thin_structure import scene_files, read_rgb
        sites = ROOT / "outputs/part3/research-pilots-20261127/stereo-thin-structure-001/sites.json"
        for name in sorted(json.loads(sites.read_text())):
            yield name, read_rgb(scene_files(name)["im0.png"])


def memory_efficient_attention(self, x, context=None, mask=None, rescale_attention=True):
    # Preserve the upstream self-attention scale. Four dimensions let PyTorch
    # dispatch the fused CUDA kernel in place of materializing a full score matrix.
    assert mask is None
    source = x if context is None else context
    def heads(tensor):
        return tensor.reshape(tensor.shape[0], -1, self.heads, self.dim_head).transpose(1, 2)
    q, k, v = heads(self.to_q(x)), heads(self.to_k(source)), heads(self.to_v(source))
    scale = None
    if context is None and rescale_attention:
        tokens = x.shape[1]
        scale = math.sqrt(math.log(tokens) / math.log(tokens * 4) / self.dim_head)
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)
    return self.to_out(output.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))


def load_model():
    from depthfm import DepthFM
    from diffusers import AutoencoderKL
    from attention import CrossAttention
    vae = AutoencoderKL.from_pretrained(str(VAE), local_files_only=True, use_safetensors=True)
    # The published checkpoint stores OmegaConf hyperparameters with its weights.
    original_load = torch.load
    def load_published(path, **kwargs):
        assert Path(path).resolve() == CHECKPOINT
        return original_load(path, weights_only=False, **kwargs)
    with patch.object(AutoencoderKL, "from_pretrained", return_value=vae), patch.object(torch, "load", load_published):
        net = DepthFM(str(CHECKPOINT))
    for layer in net.model.modules():
        if isinstance(layer, CrossAttention):
            layer.forward = memory_efficient_attention.__get__(layer)
    net.vae.enable_slicing()
    net.model.dtype = torch.float16
    return net.cuda().eval()


def predict(net, image, edge, seed):
    width, height = image.shape[1], image.shape[0]
    size = tuple(max(64, round(int(n * edge / max(height, width)) / 64) * 64) for n in (width, height))
    resized = Image.fromarray(np.ascontiguousarray(image)).resize(size, Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        result = net.predict_depth(tensor, num_steps=2, ensemble_size=4)[0, 0].float().cpu().numpy()
    assert result.shape == size[::-1] and np.isfinite(result).all() and np.ptp(result) > .99
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", nargs="+", choices=("nyu", "ibims", "stereo"))
    parser.add_argument("--edge", type=int, default=640)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(2)
    prefix = f"sdpa{args.edge}-seed{args.seed_offset}"
    folder = OUT / prefix
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"model_sha256": digest(CHECKPOINT), "vae_sha256": digest(VAE / "diffusion_pytorch_model.safetensors"),
            "vae_config_sha256": digest(VAE / "config.json"), "code_sha256": digest(Path(__file__)),
            "repo_commit": "da632c8118e41cc64ca191a13314e2db1a7722d9",
            "vae_commit": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14", "steps": 2, "ensemble": 4,
            "long_edge": args.edge, "seed_offset": args.seed_offset, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "autocast": "float16", "scope": "development and external only"}
    assert spec["vae_sha256"] == "a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c"
    if (folder / "model.json").exists():
        assert json.loads((folder / "model.json").read_text()) == spec
    else:
        save_json(folder / "model.json", spec)
    net = load_model()
    for cohort in args.cohort:
        dest = folder / cohort
        dest.mkdir(exist_ok=True)
        for n, (name, im) in enumerate(rgb_inputs(cohort), 1):
            if args.only and name not in args.only:
                continue
            path = dest / (name + ".npy")
            receipt = dest / (name + ".json")
            if receipt.exists() and path.exists() and json.loads(receipt.read_text())["sha256"] == digest(path):
                continue
            seed = (int(hashlib.sha256((cohort + "/" + name).encode()).hexdigest()[:8],16) + args.seed_offset) % (2**32)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            result = predict(net, im, args.edge, seed)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, result, allow_pickle=False)
            tmp.replace(path)
            save_json(receipt, dict(seed=seed, input_rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                                    seconds=seconds, peak_bytes=torch.cuda.max_memory_allocated(), sha256=digest(path)))
            if n == 1 or n % 50 == 0:
                print(cohort, n, name, round(seconds, 3), flush=True)


if __name__ == "__main__":
    main()
