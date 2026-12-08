"""Retrieve the official right-reference Middlebury disparity PFM files."""
from __future__ import annotations

from hashlib import sha256
import numpy as np
from pathlib import Path
from urllib.request import Request, urlopen

from nyu import ROOT, dev_core

ASSETS = ROOT/"sources/datasets/middlebury-mobile-2021"
BASE = "https://vision.middlebury.edu/stereo/data/scenes2021/data"
SCENES = ("artroom1", "bandsaw1", "chess1", "curule1", "ladder1", "octogons1", "pendulum1",
          "podium1", "skates1", "skiboots1", "traproom1")
OFFICIAL_PAGE = "https://vision.middlebury.edu/stereo/data/scenes2021/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/142.0.0.0 Safari/537.36"


def parse_header(payload):
    parts = payload.split(b"\n", 3)
    assert len(parts) == 4 and parts[0] == b"Pf"
    width, height = map(int, parts[1].split())
    scale = float(parts[2])
    assert width > 0 and height > 0 and scale != 0.
    return width, height, scale, parts[3]


def decode_pfm(payload):
    width,height,scale,data=parse_header(payload)
    dtype=np.dtype("<f4" if scale<0 else ">f4")
    disparity=np.frombuffer(data,dtype=dtype).reshape(height,width)
    return np.flipud(disparity).astype(np.float32),dict(width=width,height=height,scale=scale)


def acquire(folder):
    records = []
    referer = f"{BASE}/artroom1/"
    for scene in SCENES:
        url = f"{BASE}/{scene}/disp1.pfm"
        target = ASSETS/scene/"disp1.pfm"
        target.parent.mkdir(parents=True, exist_ok=True)
        request = Request(url,headers={"User-Agent":USER_AGENT,"Referer":referer,"Accept":"*/*"})
        with urlopen(request,timeout=45) as response:
            assert response.status == 200
            chunks = bytearray()
            while chunk := response.read(1024*1024):
                chunks.extend(chunk)
                assert len(chunks)<=20*1024**2
            payload = bytes(chunks)
            response_url = response.geturl()
            content_length = response.headers.get("Content-Length")
        width,height,scale,data = parse_header(payload)
        assert len(data)==width*height*4 and (not content_length or len(payload)==int(content_length))
        disparity,header=decode_pfm(payload)
        assert disparity.shape==(height,width)
        temporary = target.with_name(f".{target.name}.{sha256(payload).hexdigest()}.part")
        temporary.write_bytes(payload)
        temporary.replace(target)
        item=dict(scene=scene,name="disp1.pfm",url=url,response_url=response_url,path=target.relative_to(ROOT).as_posix(),
                  bytes=len(payload),sha256=sha256(payload).hexdigest(),content_length=content_length,
                  pfm=dict(width=width,height=height,scale=scale,endianness="little" if scale<0 else "big",
                           positive_finite=int((np.isfinite(disparity)&(disparity>0)).sum())),
                  referer=referer,user_agent=USER_AGENT)
        records.append(item)
        print(f"Downloaded {scene}/disp1.pfm {len(payload)} bytes",flush=True)
    dev_core.dump(folder/"assets.json",records)
    return dict(scenes=SCENES,files=len(records),official_page=OFFICIAL_PAGE,
                bytes=sum(r["bytes"] for r in records),right_pfm_sha256={r["scene"]:r["sha256"] for r in records})
