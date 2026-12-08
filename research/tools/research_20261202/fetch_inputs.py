"""Resume independent byte ranges of the public ETH3D and iBims archives."""
import argparse
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "eth": ("eth3d-two-view", "https://www.eth3d.net/data/", {
        "two_view_training.7z": 14283045, "two_view_training_gt.7z": 14863383}),
    "ibims": ("ibims1-vga", "https://dataserv.ub.tum.de/public.php/dav/files/m1455541/", {
        "ibims1_core_mat.zip": 169453682}),
}


def fetch(source):
    folder, base, inventory = FILES[source]
    home = ROOT / "sources/datasets" / folder
    home.mkdir(parents=True, exist_ok=True)
    auth = ["-u", "m1455541:", "-H", "X-Requested-With: XMLHttpRequest"] if source == "ibims" else []
    if source == "ibims":
        for small in ("Ibims_Dataset.sha512", "imagelist.txt", "evaluation_scripts.zip"):
            dest = home / small
            if not dest.is_file():
                part = dest.with_suffix(".partial")
                subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--max-time", "90", *auth,
                                "-o", str(part), base + small], check=True)
                part.replace(dest)
    jobs = []
    for name, total in inventory.items():
        target = home / name
        if target.exists() and target.stat().st_size == total:
            continue
        chunks = home / (name + ".parts")
        chunks.mkdir(exist_ok=True)
        block = 512 * 1024
        for start in range(0, total, block):
            jobs.append((name, total, start, min(start + block, total) - 1, chunks / f"{start:010d}"))

    def get(job):
        name, total, start, end, dest = job
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return
        last = ""
        for attempt in range(9):
            part = dest.with_suffix(".partial")
            status = subprocess.run(["curl.exe", "-fsSL", "--connect-timeout", "18", "--max-time", "95",
                                     *auth, "-r", f"{start}-{end}", "-o", str(part), "-w", "%{http_code}",
                                     base + name], capture_output=True, text=True)
            last = status.stdout + status.stderr
            if status.returncode == 0 and status.stdout == "206" and part.stat().st_size == end - start + 1:
                os.replace(part, dest)
                return
            time.sleep(min(attempt + 1, 5))
        raise IOError(f"{name} bytes {start}-{end}: {last}")
    with ThreadPoolExecutor(max_workers=20 if source == "ibims" else 12) as pool:
        for i, _ in enumerate(pool.map(get, jobs), 1):
            if i % 24 == 0:
                print(source, i, "/", len(jobs), flush=True)
    for name, total in inventory.items():
        dest = home / name
        if not dest.exists() or dest.stat().st_size != total:
            chunks = home / (name + ".parts")
            built = dest.with_suffix(".assembling")
            with built.open("wb") as stream:
                for piece in sorted(chunks.glob("[0-9]" * 10)):
                    stream.write(piece.read_bytes())
            assert built.stat().st_size == total
            os.replace(built, dest)
        if source == "ibims":
            expected = {line.split()[1]: line.split()[0] for line in (home / "Ibims_Dataset.sha512").read_text().splitlines()}
            for input_name in (name, "imagelist.txt", "evaluation_scripts.zip"):
                with (home / input_name).open("rb") as stream:
                    assert hashlib.file_digest(stream, "sha512").hexdigest() == expected[input_name]
        else:
            subprocess.run(["tar.exe", "-xf", str(dest), "-C", str(home)], check=True)
        print(name, "verified or extracted", total, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=FILES)
    fetch(ap.parse_args().source)
