"""Validate the bound delivery using metadata and file hashes, no dataset access."""
from __future__ import annotations
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/part3/continuation-20261112'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    target = OUT/'DELIVERY_VALIDATION.json'
    if target.exists():
        raise FileExistsError('Validation record is immutable; select a new explicit name for a new delivery')
    bound = read(OUT/'CURRENT_METHODS.json')
    checks = {}
    assert all(v['status'] != 'running' for v in bound['runs'].values())
    checks['no_bound_running_runs'] = True
    report = ROOT/bound['report']
    assert sha(report) == bound['report_sha256']
    text = report.read_text(encoding='utf-8')
    assert '\ufffd' not in text and not re.search(r'【待|TODO|PLACEHOLDER', text)
    checks['report_hash_and_no_placeholder'] = True
    linked = []
    for target_ref in re.findall(r'\]\(([^\n)]+)\)', text):
        if re.match(r'https?://|mailto:|#', target_ref):
            continue
        ref = target_ref.strip('<>').split('#', 1)[0]
        path = Path(ref) if Path(ref).is_absolute() else report.parent/ref
        # The successful record written below is this one self-reference.
        assert path.exists() or path.resolve() == target.resolve(), str(path)
        linked.append(str(path.resolve()))
    checks['local_report_links_exist'] = len(linked)
    hashes = 0
    for spec in bound['methods'].values():
        for rel, value in spec['runtime_checks'].items():
            assert sha(ROOT/rel) == value['sha256'], rel
            run = read(OUT/value['bound_run']/'run.json')
            assert run['status'] == 'completed'
            sources = {p.replace('\\', '/'): digest for p, digest in run['source_sha256'].items()}
            assert sources[rel.replace('\\', '/')] == value['sha256']
            hashes += 1
        for rel, expected in spec['artifact_sha256'].items():
            assert sha(ROOT/rel) == expected, rel
            hashes += 1
    checks['method_source_and_artifact_hashes_verified'] = hashes
    for rel, expected in bound['code_sha256'].items():
        assert sha(ROOT/rel) == expected, rel
    checks['all_current_continuation_code_bound'] = len(bound['code_sha256'])
    for name, value in bound['runs'].items():
        assert sha(ROOT/value['metadata']) == value['metadata_sha256'], name
        if 'result' in value:
            assert sha(ROOT/value['result']) == value['result_sha256'], name
    checks['all_run_metadata_and_result_hashes_verified'] = len(bound['runs'])
    controls = read(OUT/'protected_test_controls.json')
    for rel, expected in controls.items():
        assert sha(ROOT/rel) == expected, rel
    checks['protected_test_control_hashes_unchanged'] = len(controls)
    assert bound['ID451_included'] and bound['no_claim_of_final_test']
    checks['scope_ID451_and_test_deferred'] = True
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        passed=True, checks=checks, binding_sha256=sha(OUT/'CURRENT_METHODS.json'),
        report=bound['report'], no_dataset_or_GT_access=True,
        scope='metadata/hash/document integrity only; scientific evidence remains in bound runs')
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
