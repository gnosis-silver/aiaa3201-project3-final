"""Fetch only the declared public Middlebury 2021 scene files."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import monotonic
from urllib.request import Request, urlopen

from protocol import ROOT, dev_core, event, fingerprints

BASE = "https://vision.middlebury.edu/stereo/data/scenes2021/"
SCENES = ("artroom1", "bandsaw1", "chess1", "curule1", "ladder1", "octogons1", "pendulum1",
          "podium1", "skates1", "skiboots1", "traproom1")
INPUTS = ("im0.png", "im1.png", "calib.txt")
REFERENCE = "disp0.pfm"
ASSETS = ROOT/"sources/datasets/middlebury-mobile-2021"
SOURCE_NOTE = ROOT/"sources/web-evidence/2026-11-19-middlebury-mobile-2021.md"


def receive(scene, name):
    url = f"{BASE}data/{scene}/{name}"
    target = ASSETS/scene/name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return dict(scene=scene, name=name, url=url, path=target.relative_to(ROOT).as_posix(),
                    bytes=target.stat().st_size, sha256=dev_core.legacy.sha(target), reused=True)
    started = monotonic()
    response_url = url
    for attempt in range(1, 4):
        try:
            request = Request(url, headers={"User-Agent":"Mozilla/5.0", "Referer":BASE})
            with urlopen(request, timeout=20) as response:
                assert response.status == 200
                response_url = response.geturl()
                payload = bytearray()
                while chunk := response.read(256*1024):
                    payload.extend(chunk)
                    if len(payload) > 24*1024**2 or monotonic()-started > 120:
                        raise ValueError(f"asset size or time exceeded: {url}")
                if response.headers.get("Content-Length"):
                    assert len(payload) == int(response.headers["Content-Length"])
            if name.endswith(".png"):
                assert bytes(payload[:8]).hex() == "89504e470d0a1a0a"
            elif name.endswith(".pfm"):
                assert bytes(payload[:3]) == bytes((80, 102, 10))
            else:
                assert payload.startswith(b"cam0=")
            target.write_bytes(payload)
            return dict(scene=scene, name=name, url=url, response_url=response_url, path=target.relative_to(ROOT).as_posix(),
                        bytes=len(payload), sha256=sha256(payload).hexdigest(), attempts=attempt)
        except Exception as error:
            event("asset_retry", scene=scene, file=name, attempt=attempt, error=str(error))
            if attempt == 3:
                raise


def acquire(run):
    assert SOURCE_NOTE.is_file()
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(receive, scene, name) for scene in SCENES for name in (*INPUTS, REFERENCE)]
        records = []
        for future in pending:
            entry = future.result()
            records.append(entry)
            event("asset", scene=entry["scene"], name=entry["name"], size=entry["bytes"])
    dev_core.dump(run/"assets.json", records)
    return dict(scenes=SCENES, files=len(records), source=BASE, bytes=sum(r["bytes"] for r in records),
                source_note_sha256=fingerprints([SOURCE_NOTE]),
                assets_sha256={row["path"]: row["sha256"] for row in records})
