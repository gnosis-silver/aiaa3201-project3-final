"""Acquire the four registered official TUM archives with resumable byte ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'sources/datasets/tum-rgbd-motion-2026-11-20'
SEQUENCES = {
    'freiburg1_xyz': 448_204_271,
    'freiburg1_desk': 344_011_403,
    'freiburg3_structure_texture_near': 567_005_874,
    'freiburg3_long_office_household': 1_483_556_251,
}
CHUNK = 32 << 20
HOST = 'webshare.cvg.cit.tum.de'


def source_url(name):
    return f'https://{HOST}/g/rgbd/dataset/{name.split("_")[0]}/rgbd_dataset_{name}.tgz'


def archive_path(name):
    return DATA / 'archives' / f'rgbd_dataset_{name}.tgz'


def sha_file(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fetch_piece(url, total, start, path):
    end = min(start + CHUNK, total) - 1
    size = end - start + 1
    if path.is_file() and path.stat().st_size == size:
        return
    headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
    partial = path.with_suffix('.partial')
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, timeout=(12, 40), stream=True) as response:
                if (response.status_code != 206 or urlparse(response.url).hostname != HOST or
                        response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}'):
                    raise OSError(f'Unexpected range response {response.status_code}: {response.headers.get("Content-Range")}')
                with partial.open('wb') as stream:
                    for block in response.iter_content(1 << 20):
                        stream.write(block)
                if partial.stat().st_size != size:
                    raise OSError('Truncated transfer')
            partial.replace(path)
            return
        except (OSError, requests.RequestException) as error:
            print(f'{path.name} attempt {attempt + 1}: {error}', flush=True)
            if attempt == 2:
                raise


def main():
    archives = DATA / 'archives'
    archives.mkdir(parents=True, exist_ok=True)
    tasks = []
    pieces = {}
    for name, size in SEQUENCES.items():
        target = archive_path(name)
        if target.is_file():
            if target.stat().st_size != size:
                raise ValueError(f'Unexpected existing size at {target}')
            continue
        pieces[name] = [archives / f'{name}-{start // CHUNK:03}.part' for start in range(0, size, CHUNK)]
    # Spread the first requests over different archives and retain completed pieces for retry.
    for index in range(max(map(len, pieces.values()), default=0)):
        for name, parts in pieces.items():
            if index < len(parts):
                tasks.append((name, index, parts[index]))
    done = dict.fromkeys(pieces, 0)
    with ThreadPoolExecutor(max_workers=10) as pool:
        pending = {pool.submit(fetch_piece, source_url(n), SEQUENCES[n], i * CHUNK, p): n for n, i, p in tasks}
        for future in as_completed(pending):
            name = pending[future]
            future.result()
            done[name] += 1
            if done[name] == len(pieces[name]) or done[name] % 4 == 0:
                print(f'{name}: {done[name]}/{len(pieces[name])} byte ranges', flush=True)
            if done[name] == len(pieces[name]):
                target = archive_path(name)
                merged = target.with_suffix('.assembling')
                with merged.open('wb') as stream:
                    for piece in pieces[name]:
                        with piece.open('rb') as f:
                            while block := f.read(1 << 20):
                                stream.write(block)
                if merged.stat().st_size != SEQUENCES[name]:
                    raise OSError(f'Incorrect assembled archive size for {name}')
                with merged.open('rb') as f:
                    assert f.read(2) == b'\x1f\x8b'
                merged.replace(target)
                for piece in pieces[name]:
                    piece.unlink()
    entries = {name: dict(path=archive_path(name).relative_to(ROOT).as_posix(), url=source_url(name),
                          bytes=size, sha256=sha_file(archive_path(name))) for name, size in SEQUENCES.items()}
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(), archives=entries)
    path = DATA / 'downloads.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


if __name__ == '__main__':
    main()
