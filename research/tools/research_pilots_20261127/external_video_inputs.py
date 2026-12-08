"""Recover the seven original long cuts from the teammate's recorded archive."""

import argparse
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from pilot_io import ROOT, dev_core


PACKAGE_SHA = "45b2a728160787099652d81f1e4915ec816719948f4cf7824253684128b1a2f6"
PACKAGE_COMMIT = "24246c66ead1b9b47cf6a7601f1b14d50a1694b2"
SOURCE = ROOT / "sources/partner-deliveries/2026-11-29-video"
LEDGER = SOURCE / "input-ledger.json"
ORIGINAL = SOURCE / "run_external_eval.py"
CLIPS = SOURCE / "clips_15s"


def visualized_frames(content):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames", "-of", "json", "-i", "pipe:0"
    ], input=content, check=True, capture_output=True)
    return int(json.loads(probe.stdout)["streams"][0]["nb_frames"])


def prepare(archive):
    assert dev_core.legacy.sha(archive) == PACKAGE_SHA
    with ZipFile(archive) as bundle:
        entries = {key.replace("\\", "/").split("/", 1)[1]: key for key in bundle.namelist()}
        long_version = json.loads(bundle.read(entries["bilibili/clip_manifest_15s.json"]))
        short_version = json.loads(bundle.read(entries["bilibili/clip_manifest.json"]))
        assert len(long_version) == len(short_version) == 7
        assert [row["id"] for row in long_version] == [row["id"] for row in short_version]
        SOURCE.mkdir(exist_ok=True)
        CLIPS.mkdir(exist_ok=True)
        ledger = []
        for long, short in zip(long_version, short_version, strict=True):
            name = long["output"]
            assert name == short["output"] == Path(name).name and short["frames"] == 70
            original_clip = CLIPS / name
            original_clip.write_bytes(bundle.read(entries[f"bilibili/clips_15s/{name}"]))
            assert original_clip.stat().st_size == long["bytes"]
            assert dev_core.legacy.sha(original_clip) == long["sha256"]
            comparison = Path(name).stem + "_comparison.mp4"
            display_count = visualized_frames(bundle.read(entries[f"bilibili/visualizations/{comparison}"]))
            assert display_count == long["frames"], (name, display_count, long["frames"])
            ledger.append(dict(id=long["id"], category=long["category"], file=name, fps=long["fps"],
                               frames=long["frames"], original_comparison_frames=display_count,
                               short_frames=short["frames"], sha256=long["sha256"]))
        ORIGINAL.write_bytes(bundle.read(entries["code/run_external_eval.py"]))
    recorded = dev_core.legacy.sha(ORIGINAL)
    dev_core.dump(LEDGER, dict(package_commit=PACKAGE_COMMIT, package_sha256=PACKAGE_SHA,
                              scoring_script_sha256=recorded, clips=ledger))
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    arguments = parser.parse_args()
    for item in prepare(arguments.archive):
        print(item["id"], item["frames"], "frames")
