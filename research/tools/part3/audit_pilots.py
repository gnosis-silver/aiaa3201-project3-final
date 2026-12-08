"""Evidence and correctness audit, using synthetic/development data only."""
from common import *
from local_pilots import guided
from local_followup import color_guided
from dav2_pilot import align
from stereo_pilots import consistency
from stereo_followup import expected_risk, nearest_fill
import subprocess

def main():
    report={'utc':stamp(),'scope':'synthetic/development only; does not open any test rows','checks':{}}
    m=manifest();ids=m['development_ids'];assert set(ids)==set(development_ids())
    for a,b in [('explore_ids','check_ids'),('explore_ids','extension_ids'),('check_ids','extension_ids')]:
        assert not ({m['group_by_id'][str(i)] for i in m[a]}&{m['group_by_id'][str(i)] for i in m[b]})
    for f in range(5):
        train={m['group_by_id'][str(i)] for i in ids if m['fold_by_id'][str(i)]!=f}
        check={m['group_by_id'][str(i)] for i in ids if m['fold_by_id'][str(i)]==f};assert not train&check
    report['checks']['development_group_separation']=True
    assert 451 in ids
    for idx in ids:assert sha(BASELINE/'raw_predictions'/f'{idx:04d}.npy')==m['baseline_fingerprints'][str(idx)],idx
    report['checks']['all_795_original_predictions_sha256_unchanged']=True
    rng=np.random.default_rng(3201);rgb=rng.integers(0,256,(32,48,3),dtype=np.uint8);p=np.full((32,48),2.,np.float32)
    assert np.max(np.abs(guided(p/10,p,3,.001)-p))<1e-4
    assert np.max(np.abs(color_guided(rgb,p,3,.001)-p))<1e-4
    report['checks']['constant_depth_preserved_by_both_guided_filters']=True
    relative=np.linspace(.1,10,32*48,dtype=np.float32).reshape(32,48);target=1/(.2*relative+.3)
    mapped,fit=align(relative,target,np.ones_like(target),False)
    assert np.max(np.abs(mapped-1/target))<1e-5
    report['checks']['inverse_affine_alignment_recovers_known_synthetic_transform']=True
    d=np.full((32,48),5,np.float32);gray=np.zeros((32,48),np.uint8)
    lr,_,good=consistency(d,d,gray,gray,{'doffs':0})
    assert good[:,5:].all() and (lr[:,5:]==0).all() and not good[:,:5].any()
    report['checks']['right_to_left_disparity_coordinates_synthetic']=True
    assert abs(expected_risk(np.arange(1,5,dtype=float),np.zeros(4),.5)-2.5)<1e-12
    report['checks']['reliability_boundary_ties_have_no_spatial_preference']=True
    q=np.full((5,5),3.,np.float32);valid=np.ones((5,5),bool);valid[2,2]=False;q[2,2]=-1
    assert np.all(nearest_fill(q,valid)==3)
    report['checks']['nearest_fill_keeps_constant_surface']=True
    snapshots={};statuses={}
    for run in sorted(OUT.glob('*/run.json')):
        meta=json.loads(run.read_text(encoding='utf-8'));statuses[run.parent.name]=meta['status'];checks=[]
        for name,expected in meta.get('source_snapshot_sha256',{}).items():
            assert sha(run.parent/'source_snapshot'/name)==expected,(run,name);checks.append(name)
        snapshots[run.parent.name]=len(checks)
        if meta['status']=='completed':
            result=json.loads((run.parent/'result.json').read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
    report['checks']['all_result_json_finite']=True;report['run_statuses']=statuses;report['source_snapshot_file_counts']=snapshots
    assert all(s in ['completed','failed'] for s in statuses.values()),'unfinished run'
    # Cross-check reused source in the follow-up against the first fixed-source snapshot.
    reuse=OUT/'stereo-002/dependency_snapshot';reuse.mkdir(exist_ok=True)
    for name in ['part1_stereo.py','common.py']:
        import os
        original=(Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4])) / "src/aiaa3201_depth")/name
        reference=OUT/'stereo-001/source_snapshot'/('teammate_'+name)
        assert sha(original)==sha(reference)
        shutil.copy2(original,reuse/name)
    dump(reuse/'record.json',{'captured_utc':stamp(),'reason':'follow-up dependency closure after run; byte-identical to stereo-001 fixed source',
        'sha256':{f.name:sha(f) for f in reuse.glob('*.py')}})
    test=subprocess.run([sys.executable,'-m','unittest','test_evaluate_nyu','-v'],cwd=ROOT/'tools/part2',capture_output=True,text=True)
    (OUT/'evaluator-unittest.log').write_text(test.stdout+test.stderr,encoding='utf-8');assert test.returncode==0
    report['checks']['original_NYU_evaluator_unit_tests']=True
    report['test_rows_read_by_pilot_code']=False
    report['note']='Data access assertion and run ID manifests restrict these scripts to development; this is not an OS-level file-read trace.'
    dump(OUT/'audit.json',report);event('audit_passed',checks=report['checks']);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
