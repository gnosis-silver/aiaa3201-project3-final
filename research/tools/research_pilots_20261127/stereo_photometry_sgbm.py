"""Check a global intensity correction through the existing trainQ SGBM pipeline."""

from pathlib import Path

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import CACHE, TEAM
from stereo_border_support import legacy
from stereo_photometry import SPEC as LOCAL_SPEC, STAGE as LOCAL_STAGE, reference_domains, tally, train_paths, train_scene


STAGE = "stereo-photometry-sgbm"
SPEC = Path(__file__).with_name("stereo_photometry_sgbm_spec.json")


def align_quantiles(left, right, quantiles):
    source, target = [np.quantile(image, quantiles) for image in (right, left)]
    matrix = np.column_stack((source, np.ones_like(source)))
    (gain, offset), _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    assert rank == 2 and gain > 0
    return np.rint((gain * right + offset).clip(0, 255)).astype(np.uint8), (float(gain), float(offset))


def main():
    local = document(LOCAL_SPEC)[LOCAL_STAGE]
    scenes = [*local["trainq_scenes"], *local["real_pairs"].values()]
    reverse = {variant: original for original, variant in local["real_pairs"].items()}
    inputs = [path for scene in scenes for path in (*train_paths(scene), CACHE / f"{scene}.npz")]
    deps = (LOCAL_SPEC, Path(__file__).with_name("stereo_photometry.py"),
            Path(__file__).with_name("stereo_border_support.py"), Path(__file__).with_name("stereo.py"),
            ROOT / "tools/part3/stereo_pilots.py")
    team_sources = [TEAM / "src/aiaa3201_depth" / name for name in ("part1_stereo.py", "common.py")]
    rows = []
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), inputs, deps, SPEC) as (folder, cfg):
        hashes = {path.name: dev_core.legacy.sha(path) for path in team_sources}
        for scene in scenes:
            left, right, gt, mask, calib, _ = train_scene(scene)
            a, b = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (left, right)]
            adjusted, (gain, offset) = align_quantiles(a, b, cfg["quantiles"])
            with np.load(CACHE / f"{scene}.npz", allow_pickle=False) as previous:
                raw_cache, kept_cache = previous["sgbm"], previous["trusted"].astype(bool)
            for method, gray_right in (("original", b), ("global_affine", adjusted)):
                winner, retained, _, settings = legacy(a, gray_right, calib, "none", local["lr_tolerance_px"],
                                                       max(local["windows"]) // 2)
                if method == "original":
                    assert np.array_equal(winner, raw_cache) and np.array_equal(retained > 0, kept_cache), scene
                mask_domains, _ = reference_domains(gt, mask, settings["numDisparities"], b / 255, local)
                score = tally(winner, retained > 0, gt, mask_domains["all_common"], local["correct_tolerance_px"])
                rows.append(dict(scene=scene, family=reverse.get(scene, scene), alternate_right=scene in reverse,
                                 method=method, gain=gain if method == "global_affine" else 1.0,
                                 offset_8bit=offset if method == "global_affine" else 0.0, **score))
        assert hashes == {path.name: dev_core.legacy.sha(path) for path in team_sources}
        dev_core.csvout(folder / "sgbm-light-scores.csv", rows)
        dev_core.dump(folder / "result.json", dict(scope=cfg["protocol"], cv2_version=cv2.__version__,
                      replayed_trainq=len(scenes), team_source_sha256=hashes, scores=rows))


if __name__ == "__main__":
    main()
