"""Metadata-only continuation inventory; never opens images, predictions or GT."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/part3/continuation-20261112'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def inventory():
    rows = {}
    for path in sorted(OUT.glob('*/run.json')):
        m = read(path)
        rows[path.parent.name] = {k: m[k] for k in
            ['status', 'workstream', 'started_utc', 'completed_utc', 'pid', 'reason'] if k in m}
        rows[path.parent.name]['metadata'] = str(path.relative_to(ROOT))
        rows[path.parent.name]['metadata_sha256'] = sha(path)
        result = path.parent / 'result.json'
        if result.is_file():
            rows[path.parent.name]['result'] = str(result.relative_to(ROOT))
            rows[path.parent.name]['result_sha256'] = sha(result)
    return rows


def snapshot():
    rows = inventory()
    ledger = read(OUT / 'ledger.json')
    ledger['last_snapshot_utc'] = stamp()
    ledger['run_status'] = rows
    ledger['status_counts'] = dict(collections.Counter(v['status'] for v in rows.values()))
    for line in ['calibration', 'application', 'stereo', 'structure', 'video']:
        rr = [k for k, v in rows.items() if v.get('workstream') == line]
        ledger['lines'][line] = dict(
            status='active' if any(rows[k]['status'] == 'running' for k in rr)
                   else 'completed_with_retained_history', runs=rr)
    write(OUT / 'ledger.json', ledger)
    return rows, ledger


def bind(selection_path):
    selection = read(selection_path)
    rows, ledger = snapshot()
    running = [k for k, v in rows.items() if v['status'] == 'running']
    if running:
        raise RuntimeError('Cannot finalize while science or verification is active: ' + ', '.join(running))
    target = OUT / 'CURRENT_METHODS.json'
    if target.exists():
        raise FileExistsError('Do not replace the bound continuation delivery')
    controls = read(OUT / 'protected_test_controls.json')
    for rel, digest in controls.items():
        if sha(ROOT / rel) != digest:
            raise AssertionError('Protected control changed: ' + rel)
    files = {}
    for role, spec in selection['methods'].items():
        runtime = {}
        for rel, evidence_run in spec['runtime_bindings'].items():
            m = read(OUT / evidence_run / 'run.json')
            expected = {k.replace('\\', '/'): v for k, v in m['source_sha256'].items()}
            normalized = rel.replace('\\', '/')
            digest = sha(ROOT / rel)
            if digest != expected[normalized]:
                raise AssertionError('Runtime differs from its validation/evaluation snapshot: ' + rel)
            runtime[rel] = dict(sha256=digest, bound_run=evidence_run)
        artifacts = {}
        for rel in spec.get('artifacts', []):
            if not (ROOT / rel).is_file():
                raise FileNotFoundError(rel)
            artifacts[rel] = sha(ROOT / rel)
        files[role] = dict(**spec, runtime_checks=runtime, artifact_sha256=artifacts)
    report = selection['report']
    if not (ROOT / report).is_file():
        raise FileNotFoundError(report)
    current_code = {str(p.relative_to(ROOT)): sha(p)
                    for p in sorted(Path(__file__).parent.glob('*.py'))}
    data = dict(created_utc=stamp(), scope='repeated development; NYU654 test deferred',
                report=report, report_sha256=sha(ROOT / report),
                methods=files, runs=rows, code_sha256=current_code,
                protected_test_controls_unchanged=True,
                selected_evidence=selection.get('selected_evidence', []),
                failures_and_superseded_preserved=True,
                no_test_image_or_GT_read_by_this_metadata_tool=True,
                no_claim_of_final_test=True, ID451_included=True)
    write(target, data)
    ledger['delivery'] = dict(path=str(target.relative_to(ROOT)), sha256=sha(target),
                              created_utc=data['created_utc'])
    ledger['status'] = 'continuation_round_delivered; final_test_and_team_adoption_pending'
    write(OUT / 'ledger.json', ledger)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bind', type=Path)
    args = ap.parse_args()
    if args.bind:
        target = bind(args.bind)
        print(json.dumps(dict(bound=str(target), sha256=sha(target)), ensure_ascii=False))
    else:
        rows, ledger = snapshot()
        print(json.dumps(dict(as_of=ledger['last_snapshot_utc'], counts=ledger['status_counts'],
            active=[k for k, v in rows.items() if v['status'] == 'running']), ensure_ascii=False))


if __name__ == '__main__':
    main()
