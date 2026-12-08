"""Paths and local receipts shared by the three pilot studies."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS / "research_20261118"))

from protocol import dev_core, document, fingerprints

SPEC = Path(__file__).with_name("spec.json")
FORMAL = ROOT / "outputs/part2/part2a_nyu/test-frozen-20261114-001"


@contextmanager
def run(stage, script, inputs, extra_sources=(), specification=SPEC):
    parser = argparse.ArgumentParser(description=__import__("__main__").__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = ROOT / "outputs/part3/research-pilots-20261127" / f"{stage}-{args.attempt:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    source_dir = folder / "source_snapshot"
    source_dir.mkdir()
    sources = [script, Path(__file__), specification]
    for source in sources:
        shutil.copy2(source, source_dir / source.name)
    paths = [*inputs, FORMAL / "FROZEN_PLAN.json", FORMAL / "RESULTS.json"]
    start = fingerprints(paths)
    receipt = {
        "status": "running",
        "stage": stage,
        "input_sha256": start,
        "source_sha256": fingerprints([*sources, *extra_sources]),
        "test_scope": "Only the frozen test plan/result receipts are hashed. No test RGB, depth or predictions are read.",
    }
    dev_core.dump(folder / "run.json", receipt)
    try:
        yield folder, document(specification)[stage]
        assert start == fingerprints(paths)
        assert (folder / "result.json").is_file()
        receipt["status"] = "completed"
        receipt["output_sha256"] = fingerprints(sorted(
            path for path in folder.iterdir() if path.is_file() and path.name != "run.json"
        ))
    except Exception as exc:
        receipt["status"] = "failed"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dev_core.dump(folder / "run.json", receipt)
