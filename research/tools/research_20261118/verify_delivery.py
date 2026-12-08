"""Check the numerical evidence and immutable inputs for this research round."""
from __future__ import annotations

import csv

import numpy as np

from protocol import DATA, DEVELOPMENT, OLD_INPUTS, OUTPUT, ROOT, cv_tables, dev_core, document

SELECTED = (
    'prepare-002','nyu-001','nyu-expand-001','card-structure-001','crop-001','crop-expand-001',
    'video-001','video-evidence-002','video-cue-001','stereo-003','stereo-expand-001',
    'stereo-stress-001','plane-audit-001','plane-reviewed-001','examples-003','reviewed-figures-001',
)


def rows(path):
    with path.open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def results(name):
    return document(OUTPUT/name/'result.json')


def near(a,b,atol=8e-8):
    assert abs(a-b)<=atol,(a,b)


def main():
    sha = dev_core.legacy.sha
    attempts = {}
    for path in OUTPUT.glob('*/run.json'):
        run = document(path)
        assert run['status'] in ('completed','failed'),path
        attempts[path.parent.name] = run['status']
        for origin, expected in run['source_sha256'].items():
            snapshot = path.parent/'source_snapshot'/origin.split('/')[-1]
            assert sha(snapshot)==expected,snapshot
    assert all(attempts[name]=='completed' for name in SELECTED)
    preparation = document(OUTPUT/'prepare-002/samples.json')
    ids,groups,_,_,prior_scores = cv_tables()
    prior_inputs = document(OLD_INPUTS)
    for relative, expected in preparation['input_sha256'].items():
        assert sha(ROOT/relative)==expected,relative
    assert sha(DATA)==prior_inputs['data_sha256']
    for image_id in ids:
        file = DEVELOPMENT/'raw_predictions'/f'{image_id:04d}.npy'
        assert sha(file)==prior_inputs['prediction_sha256'][str(image_id)],file

    metrics = rows(OUTPUT/'nyu-expand-001/full_development.csv')
    assert len(metrics)==4*795
    recovered = {}
    for method in ('raw','uniform','strict','inverse_affine'):
        subset = [r for r in metrics if r['method']==method]
        assert len(subset)==795 and {int(r['id']) for r in subset}==set(ids)
        recovered[method] = float(np.mean([float(r['AbsRel']) for r in subset]))
        near(recovered[method],results('nyu-expand-001')['full_development'][method]['AbsRel'])
    worst_old_prediction_error = max(abs(float(r['AbsRel'])-float(prior_scores[int(r['id'])]['AbsRel']))
                                     for r in metrics if r['method']=='strict')
    assert worst_old_prediction_error<2e-7

    reviewed = results('plane-reviewed-001')
    per_plane = rows(OUTPUT/'plane-reviewed-001/checked_plane_regions.csv')
    assert reviewed['reviewed']==93
    for name,info in reviewed['results'].items():
        subset = [r for r in per_plane if r['block']==name and r['category']=='slanted' and r['method']=='raw']
        assert len(subset)==len(info['slanted_ids'])
    for name,file in [('nyu-001','cards.csv'),('nyu-expand-001','cards.csv'),
                      ('card-structure-001','four_way_cards.csv')]:
        card = rows(OUTPUT/name/file)
        assert all(int(r['fixed'])+int(r['created'])==int(r['answer_changed']) for r in card)
        assert not any(int(r['answer_changed']) for r in card if r['operation']=='click' and r['method']=='strict')
        for r in card:
            assert int(r['pixels'])==int(r['reference_foreground'])+int(r['reference_background'])
            assert int(r['wrong'])==int(r['miss'])+int(r['over'])

    for name,size,key in [('crop-001',25,'crop_initial'),('crop-expand-001',50,'crop_expansion')]:
        info = results(name)
        table = rows(OUTPUT/name/'per_comparison.csv')
        assert len(table)==size*4*7 and info['geometry_roundtrip_max_px']<3.1e-5
        assert {int(r['id']) for r in table}==set(preparation[key])
        for variant in ('crop','crop_anchored','original'):
            near(info['summary'][variant]['AbsRel'],np.mean([float(r['AbsRel']) for r in table
                                                          if r['treatment']==variant]))
    assert not {groups[i] for i in preparation['crop_initial']} & {groups[i] for i in preparation['crop_expansion']}

    for name,count in [('video-001',10),('video-cue-001',12)]:
        identity = document(OUTPUT/name/'target_identity.json')
        assert len(identity)==count
        assert all(r['target_sha256']['valid']==r['target_sha256']['irrelevant']
                   and 16 not in r['changed_rgb_frames'] for r in identity)
        observed = rows(OUTPUT/name/'per_case.csv')
        assert len(observed)==count*4
    assert results('video-cue-001')['explicit_cue']=={'valid':12,'irrelevant':0}
    assert results('video-cue-001')['result']['VDA']['fixes']==0
    assert results('video-evidence-002')['real_clip']['frames']==70
    stereo = results('stereo-expand-001')
    assert stereo['scenes']==15 and stereo['families']==12
    assert all(result['coverage']==1 for result in stereo['methods'].values())
    near(stereo['methods']['existing_continuous']['hole_mae_px'],2.8390199184417724)
    near(stereo['methods']['propagated']['hole_mae_px'],3.0067455450693767)
    assert all(r['left_right_switches']==r['matched_control_switches'] for r in stereo['evidence'])
    stress = results('stereo-stress-001')
    synthetic = stress['synthetic']['summary']
    assert synthetic['coherent_block']['surrogate_best_MAE'] < synthetic['random']['surrogate_best_MAE']
    assert synthetic['coherent_block']['existing_hole_MAE'] > synthetic['random']['existing_hole_MAE']
    checked = dict(status='passed',readable_run_count=len(attempts),runs=attempts,
                   protected_development_predictions=795,whole_matched_source_file_sha256=sha(DATA),
                   fixed_input_count=len(preparation['input_sha256']),source_snapshots_verified=True,
                   prior_calibration_max_absrel_difference=worst_old_prediction_error,
                   recovered_development_AbsRel=recovered,paired_sample_and_scoring_checks=True)
    dev_core.dump(OUTPUT/'DELIVERY_QA.json',checked)
    print(f"Verified {len(attempts)} run records, 795 prediction hashes and all five evidence lines.")


if __name__=='__main__':
    main()
