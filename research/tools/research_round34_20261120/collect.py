"""Collect just the preregistered EBB members in the two data-access stages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import struct
from zipfile import ZipFile
import zlib

from PIL import Image, ImageDraw, ImageFont
from requests import RequestException

from optical_paths import (
    EBB, INDEX, OLD_ROSTER, RemoteZip, TOOLS, bound, digest, dump, experiment, load, stage,
)


def photo_ids(index):
    original = [int(Path(item['path']).stem) for item in index['members']
                if item['path'].startswith('validation/original/')]
    old = {int(Path(item['path']).stem) for item in load(OLD_ROSTER)['files']}
    ids = sorted(cid for cid in original if cid % 4 == 2)
    assert len(ids) == len(set(ids)) == 50 and not set(ids) & old
    return ids


def retrieve(info, entry, version, target):
    for attempt in range(3):
        try:
            with RemoteZip(EBB) as remote:
                assert (remote.etag, remote.size) == (version['etag'], version['bytes'])
                extra = 30 + len(info.filename.encode('ascii')) + 4096
                remote.seek(info.header_offset)
                archive_slice = remote.read(extra + info.compress_size)
                assert archive_slice[:4] == b'PK\x03\x04'
                name_size, extra_size = struct.unpack_from('<HH', archive_slice, 26)
                assert archive_slice[30:30+name_size].decode('ascii') == info.filename
                start = 30 + name_size + extra_size
                packed = archive_slice[start:start+info.compress_size]
                if len(packed) < info.compress_size:
                    remote.seek(info.header_offset + start)
                    packed = remote.read(info.compress_size)
            break
        except (OSError, RequestException):
            if attempt == 2:
                raise
    assert info.compress_type in (0, 8)
    body = packed if info.compress_type == 0 else zlib.decompress(packed, -15)
    assert len(body) == entry['size'] and f'{zlib.crc32(body):08x}' == entry['crc32']
    target.write_bytes(body)
    with Image.open(target) as image:
        width, height = image.size
        image.verify()
    print(f'{target.name}: {width} x {height}', flush=True)
    return dict(entry, id=int(target.stem), file=target.name, sha256=digest(target),
                width=width, height=height)


def collect(cid, *, infos, entries, kind, version, folder):
    name = f'validation/{kind}/{cid}.jpg'
    return retrieve(infos[name], entries[name], version, folder / f'{cid}.jpg')


def contact_sheets(folder, ids):
    font_path = Path('C:/Windows/Fonts/segoeui.ttf')
    font = ImageFont.truetype(str(font_path), 17) if font_path.is_file() else ImageFont.load_default()
    tile_w, tile_h = 383, 291
    for start in range(0, len(ids), 9):
        subset = ids[start:start+9]
        sheet = Image.new('RGB', (3*tile_w, ((len(subset)+2)//3)*tile_h), '#fafafa')
        draw = ImageDraw.Draw(sheet)
        for i, cid in enumerate(subset):
            x, y = (i % 3)*tile_w + 12, (i // 3)*tile_h + 28
            with Image.open(folder / f'{cid}.jpg') as original:
                crop = original.convert('RGB')
            crop.thumbnail((tile_w-24, tile_h-50), Image.Resampling.LANCZOS)
            width, height = crop.size
            sheet.paste(crop, (x, y))
            draw.text((x, y-24), f'EBB {cid:03d}', font=font, fill='#101323')
            for fraction in (.2, .4, .6, .8):
                xx = x + int(width*fraction)
                yy = y + int(height*fraction)
                draw.line((xx, y, xx, y+height), fill='#bcbcc4', width=1)
                draw.line((x, yy, x+width, yy), fill='#bcbcc4', width=1)
                label = str(int(100*fraction))
                draw.text((xx-9, y+height), label, font=font, fill='#101323')
                draw.text((x+width, yy-10), label, font=font, fill='#101323')
        sheet.save(folder / f'sharp-{start//9+1:02}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('sharp', 'reference'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--lock-attempt', type=int, default=1)
    args = parser.parse_args()
    index = load(INDEX)
    inputs = [INDEX, OLD_ROSTER]
    ids = photo_ids(index)
    kind = 'original'
    if args.stage == 'reference':
        lock = stage('lock', args.lock_attempt)
        inputs += bound(lock)
        ids = [row['id'] for row in load(lock / 'annotations.json')['marked']]
        assert ids
        kind = 'bokeh'
    folder = stage(args.stage, args.attempt)
    with experiment(folder, [Path(__file__), TOOLS / 'research_round24_20261120/assets.py'],
                    inputs, dict(kind=kind, ids=ids, version=index['version'])):
        entries = {item['path']: item for item in index['members']}
        with RemoteZip(EBB) as remote, ZipFile(remote) as archive:
            assert (remote.etag, remote.size) == (index['version']['etag'], index['version']['bytes'])
            infos = {item: archive.getinfo(item) for item in (f'validation/{kind}/{cid}.jpg' for cid in ids)}
        task = partial(collect, infos=infos, entries=entries, kind=kind, version=index['version'], folder=folder)
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(task, ids))
        dump(folder / 'members.json', dict(version=index['version'], files=files))
        if kind == 'original':
            contact_sheets(folder, ids)


if __name__ == '__main__':
    main()
