"""Wait for the verified MAT, then run development-only intake and small pilots.

Stops on the first failed command. Never reads test ground truth or runs test.
Run one instance only; durable status is written beside the experiment logs.
"""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/part2/part2a_nyu"
STATUS = BASE / "continuation_status.json"
DATA = ROOT / "sources/datasets/nyuv2/nyu_depth_v2_labeled.mat"


def status(state, **extra):
    STATUS.write_text(json.dumps({"status": state, "updated_at_unix": time.time(),
                                 "test_execution": False, **extra}, indent=2) + "\n", encoding="utf-8")


def main():
    status("waiting_for_verified_dataset")
    while not DATA.exists():
        download_status = DATA.with_suffix(".mat.parts") / "status.json"
        if download_status.exists():
            try:
                record = json.loads(download_status.read_text(encoding="utf-8"))
                if record.get("status") == "failed_resumable":
                    raise RuntimeError("Downloader stopped; resume its preserved parts first")
            except json.JSONDecodeError:
                pass  # A concurrent status write is retried on the next poll.
        time.sleep(30)
    if DATA.stat().st_size != 2972037809:
        raise RuntimeError("Unexpected dataset size")
    common = ["--data", str(DATA), "--splits", "sources/datasets/nyuv2/splits.mat"]
    model = ["--repository", "sources/repositories/unidepth", "--checkpoint",
             "sources/checkpoints/unidepth-v2-vits14", "--split", "development"]
    steps = [
        ("prepare", ["tools/part2/prepare_nyu.py", *common, "--output", str(BASE / "indices")]),
        ("smoke-001", ["tools/part2/run_unidepth_nyu.py", *common, *model, "--limit", "3", "--output", str(BASE / "smoke-001")]),
        ("pilot-001", ["tools/part2/run_unidepth_nyu.py", *common, *model, "--limit", "20", "--output", str(BASE / "pilot-001")]),
    ]
    for name, arguments in steps:
        status("running", step=name)
        with (BASE / "logs" / f"auto-{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, *arguments], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    status("development_pilot_complete_review_required", next_action="Inspect development RGB/GT/predictions before full 795 development and binding the test lock")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
