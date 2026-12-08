"""Download the exact teacher-linked MAT with verified, resumable HTTP byte ranges."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

URL = "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
EXPECTED_BYTES = 2972037809


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output already exists; incomplete files must use .partial or .parts")
    parts = args.output.with_suffix(".mat.parts")
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 8 * 1024 * 1024
    count = (EXPECTED_BYTES + chunk_size - 1) // chunk_size
    status_path = parts / "status.json"
    started = time.time()

    def fetch(index: int) -> int:
        start = index * chunk_size
        stop = min(start + chunk_size, EXPECTED_BYTES) - 1
        target = parts / f"{index:04d}.part"
        expected = stop - start + 1
        for attempt in range(6):
            have = target.stat().st_size if target.exists() else 0
            if have == expected:
                return index
            if have > expected:
                raise ValueError(f"Part {index} exceeds its expected size")
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{stop}", "Accept-Encoding": "identity"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match or tuple(map(int, match.groups())) != (start + have, stop, EXPECTED_BYTES):
                        raise RuntimeError("Server did not honor the precise expected byte range")
                    with target.open("ab") as file:
                        while data := response.read(256 * 1024):
                            file.write(data)
                if target.stat().st_size == expected:
                    return index
            except Exception as exc:
                print(json.dumps({"part": index, "attempt": attempt + 1, "error": str(exc)}), flush=True)
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"Part {index} failed; resume files are preserved")

    def status(state: str, completed: int, **extra: object) -> None:
        downloaded = sum(file.stat().st_size for file in parts.glob("*.part"))
        record = {"status": state, "url": URL, "expected_bytes": EXPECTED_BYTES, "downloaded_bytes": downloaded, "completed_parts": completed, "total_parts": count, "workers": args.workers, "elapsed_seconds": time.time() - started, **extra}
        status_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record), flush=True)

    completed = 0
    status("downloading", completed)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(fetch, range(count)):
                completed += 1
                status("downloading", completed)
        temporary = args.output.with_suffix(".mat.assembling")
        digest = hashlib.sha256()
        with temporary.open("wb") as output:
            for i in range(count):
                with (parts / f"{i:04d}.part").open("rb") as file:
                    while data := file.read(8 * 1024 * 1024):
                        output.write(data)
                        digest.update(data)
        assert temporary.stat().st_size == EXPECTED_BYTES
        temporary.replace(args.output)
        status("completed", completed, sha256=digest.hexdigest())
    except Exception as exc:
        status("failed_resumable", completed, error=str(exc))
        raise


if __name__ == "__main__":
    main()
