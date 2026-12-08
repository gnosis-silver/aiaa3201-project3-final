"""Retrieve the public light-field samples and selected EBB JPEG pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
from zipfile import ZipFile
import zlib

import requests

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / 'sources/datasets/real-defocus-20261120'
STANFORD = 'https://lightfield.stanford.edu/data/'
EBB = 'https://download.ai-benchmark.com/s/ZwN65gKQnFe5LnR/download/Bokeh_Simulation_Dataset.zip'
ARCHIVES = {
    'eucalyptus': 'gum_nuts_lf/preview.zip',
    'chess': 'chess_lf/preview.zip',
    'cds': 'cds/preview.zip',
    'cds_without_plant': 'cds-noplant/preview.zip',
    'tarot_fine': 'tarot_fine_lf/preview.zip',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


class RemoteZip(io.RawIOBase):
    """Seek in an HTTP ZIP while keeping the download bounded to selected members."""

    def __init__(self, url):
        super().__init__()
        self.url = url
        self.pos = 0
        self.session = requests.Session()
        _, meta = self.fetch('0-63')
        self.size = int(meta['Content-Range'].split('/')[-1])
        self.etag = meta.get('ETag')
        self.modified = meta.get('Last-Modified')

    def fetch(self, interval):
        with self.session.get(self.url, headers={'Range': f'bytes={interval}', 'Accept-Encoding': 'identity'},
                              timeout=(10, 40), stream=True) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise IOError('Server did not honor the byte range')
            begin, end = (int(v) for v in response.headers['Content-Range'].split()[1].split('/')[0].split('-'))
            if f'{begin}-{end}' != interval:
                raise IOError(f'Unexpected content range {begin}-{end} for {interval}')
            if getattr(self, 'etag', None) and response.headers.get('ETag') != self.etag:
                raise IOError('Archive version changed during retrieval')
            result = response.content
            if len(result) != end - begin + 1:
                raise IOError('Incomplete byte range')
            return result, response.headers.copy()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        position = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise OSError('Negative ZIP seek')
        self.pos = position
        return position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.pos + count)
        if end <= self.pos:
            return b''
        if end - self.pos > 20_000_000:
            raise IOError('Range is larger than the archive index or a selected image')
        result, _ = self.fetch(f'{self.pos}-{end - 1}')
        self.pos = end
        return result

    def close(self):
        self.session.close()
        super().close()


def collect_light_field(item):
    name, tail = item
    url = STANFORD + tail
    path = DATA / 'stanford' / f'{name}.zip'
    meta_path = path.with_suffix('.json')
    if path.is_file() and meta_path.is_file():
        record = json.loads(meta_path.read_text(encoding='utf-8'))
        assert sha(path) == record['sha256']
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix('.partial')
    with requests.get(url, stream=True, timeout=(10, 40)) as response:
        response.raise_for_status()
        with scratch.open('wb') as file:
            for block in response.iter_content(1024 * 1024):
                file.write(block)
        version = {k: response.headers.get(k) for k in ('ETag', 'Last-Modified')}
    with ZipFile(scratch) as zipped:
        members = zipped.namelist()
        assert len(members) > 40
        if zipped.testzip() is not None:
            raise IOError(f'Corrupt archive {name}')
    scratch.replace(path)
    record = dict(case=name, path=path.relative_to(PROJECT).as_posix(), url=url, version=version,
                  bytes=path.stat().st_size, sha256=sha(path), members=len(members))
    write_json(meta_path, record)
    print(f'{name}: {record["bytes"]:,} bytes in {len(members)} members', flush=True)
    return record


def ebb_index():
    with RemoteZip(EBB) as remote, ZipFile(remote) as zipped:
        images = [i for i in zipped.infolist() if re.search(r'\.(jpg|jpeg|png)$', i.filename, re.I) and not i.is_dir()]
        parents = {}
        for item in images:
            key = PurePosixPath(item.filename).parent.as_posix()
            parents[key] = parents.get(key, 0) + 1
        version = dict(url=EBB, etag=remote.etag, modified=remote.modified, bytes=remote.size)
        print('EBB:', parents, flush=True)
        print('EBB examples:', [item.filename for item in images[:6]], flush=True)
        write_json(DATA / 'ebb_index.json', dict(version=version, groups=parents,
                   members=[dict(path=m.filename, size=m.file_size, crc32=f'{m.CRC:08x}') for m in images]))


def ebb_pairs():
    index = json.loads((DATA / 'ebb_index.json').read_text(encoding='utf-8'))
    paths = {item['path']: item for item in index['members']}
    candidates = sorted((PurePosixPath(p).name for p in paths if p.startswith('validation/original/')),
                        key=lambda name: int(PurePosixPath(name).stem))
    files = [f'validation/{kind}/{name}' for name in candidates[::4] for kind in ('original', 'bokeh')]
    assert len(files) == 100 and all(p in paths for p in files)
    with RemoteZip(EBB) as remote, ZipFile(remote) as archive:
        assert remote.etag == index['version']['etag']
        infos = {name: archive.getinfo(name) for name in files}

    def retrieve(name):
        target = DATA / 'ebb' / name
        meta = paths[name]
        if not target.is_file():
            with RemoteZip(EBB) as remote:
                assert remote.etag == index['version']['etag']
                item = infos[name]
                remote.seek(item.header_offset)
                packed = remote.read(30 + len(name.encode('ascii')) + 4096 + item.compress_size)
                assert packed[:4] == b'PK\x03\x04'
                filename_length, extra_length = struct.unpack_from('<HH', packed, 26)
                assert packed[30:30 + filename_length] == name.encode('ascii')
                start = 30 + filename_length + extra_length
                payload = packed[start:start + item.compress_size]
                if len(payload) < item.compress_size:
                    remote.seek(item.header_offset + start)
                    payload = remote.read(item.compress_size)
                assert item.compress_type in (0, 8)
                body = payload if item.compress_type == 0 else zlib.decompress(payload, -15)
                target.parent.mkdir(parents=True, exist_ok=True)
                draft = target.with_suffix('.partial')
                draft.write_bytes(body)
                draft.replace(target)
        body = target.read_bytes()
        assert len(body) == meta['size'] and f'{zlib.crc32(body):08x}' == meta['crc32']
        return dict(**meta, local=target.relative_to(PROJECT).as_posix(), sha256=sha(target))

    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(retrieve, files))
    write_json(DATA / 'ebb_subset.json', dict(version=index['version'], sampling='every fourth numeric validation ID', files=records))
    print(f'EBB downloaded {len(records)//2} matched pairs.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stanford', 'ebb-index', 'ebb-pairs'))
    args = parser.parse_args()
    if args.mode == 'ebb-index':
        ebb_index()
    elif args.mode == 'ebb-pairs':
        ebb_pairs()
    else:
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(collect_light_field, ARCHIVES.items()))
        write_json(DATA / 'stanford.json', records)


if __name__ == '__main__':
    main()
