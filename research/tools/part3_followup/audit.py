"""Bounded closeout checks and paired descriptive summaries; no model inference."""
from core import *
import importlib.util
from unittest.mock import patch

def local_module(name):
    spec=importlib.util.spec_from_file_location('audit_followup_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def readcsv(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8',newline='')))

def pairs(base,other,key='AbsRel',group_key='id'):
    a={r[group_key]:r for r in readcsv(base)};b={r[group_key]:r for r in readcsv(other)}
    assert set(a)==set(b)
    values=[]
    for i in a:
        if a[i].get(key) not in [None,''] and b[i].get(key) not in [None,'']:
            values.append(float(b[i][key])-float(a[i][key]))
    x=np.array(values)
    return dict(count=len(x),improved=int((x < -1e-10).sum()),worse=int((x>1e-10).sum()),
                tied=int((np.abs(x)<=1e-10).sum()),mean_delta=float(x.mean()),median_delta=float(np.median(x)))

def main():
    checks={};m=manifest();inp=json.loads((OUT/'input_manifest.json').read_text(encoding='utf-8'))
    ids=m['development_ids'];assert len(ids)==795 and set(ids)==set(old.development_ids())
    # Reject an ID outside development BEFORE the HDF5 file is opened.
    bad=next(i for i in range(1449) if i not in set(ids))
    with patch.object(h5py,'File',side_effect=RuntimeError('HDF5 must not be opened')) as mocked:
        try:next(nyu_rows([bad]))
        except AssertionError:pass
        else:raise AssertionError('development guard did not reject foreign ID')
        assert not mocked.called
    checks['development_guard_before_file_open']=True
    for i,h in inp['original_prediction_sha256'].items():
        assert sha(old.BASELINE/'raw_predictions'/f'{int(i):04d}.npy')==h, i
    checks['all_795_original_prediction_sha256_unchanged']=True
    assert sha(OLD/'manifest.json')==inp['original_manifest_sha256']
    checks['old_manifest_unchanged']=True
    assert 451 in set(ids)
    checks['ID451_retained']=True
    for p in Path(__file__).parent.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    checks['followup_python_syntax']=True
    cal=local_module('calibration');p=np.linspace(.001,20,50000,dtype=np.float32)
    for a in [.65,.94,1.,1.35]:
        for spec in cal.SPECS:
            if cal.good(a,spec):assert np.isfinite(cal.apply(p,a,spec)).all()
            if a==1 or spec['strength']==0:assert np.array_equal(cal.apply(p,a,spec),p)
    cr=json.loads((OUT/'calibration-002/result.json').read_text(encoding='utf-8'))
    for outer,params in cr['parameters'].items():
        assert int(outer) not in map(int,params['inner_scales'])
        for item in params['selections'].values():assert cal.good(params['scale'],item['spec'])
    for group in set(m['group_by_id'].values()):
        assert len({m['fold_by_id'][i] for i in m['group_by_id'] if m['group_by_id'][i]==group})==1
    checks['chosen_calibration_monotone_identity_and_grouped_inner_outer_selection']=True
    expected=json.loads((old.BASELINE/'run.json').read_text(encoding='utf-8'))['summary']
    for key in ['AbsRel','RMSE','delta1']:
        assert abs(cr['summaries']['baseline'][key]-expected[key])<1e-8
    checks['baseline_metrics_reproduced']=True
    app=local_module('application');shape=(96,128);y,x=np.indices(shape)
    image=np.ones((*shape,3),np.float32)*np.array([.2,.5,.8],np.float32)
    depth=(1+x*.03).astype(np.float32);score=np.zeros(shape,np.float32)
    v1,_,_=app.render(image,depth,score,8,depth,True,True)
    v2,_,_=app.render(image,depth,score,8,np.flip(depth,axis=1).copy(),True,True)
    errors={k:float(np.max(np.abs(v-image))) for k,v in v1.items()}
    assert max(errors.values())<5e-4,errors
    for k in v1:assert np.array_equal(v1[k],v2[k]),'GT must not change rendered output'
    assert np.allclose(rank(score),.5)
    checks['constant_RGB_render_max_error']=errors
    checks['rendered_images_independent_of_GT_and_tie_ranks_stable']=True
    # Validate saved models at load boundary and test inference without GT.
    selection=local_module('selection');post=local_module('postcalibration')
    frozen=json.loads((OUT/'postcalibration-001/frozen_rule.json').read_text(encoding='utf-8'))
    model=frozen['model']
    for k in ['mu','std','beta']:model[k]=np.asarray(model[k])
    f=post.feature(np.zeros((*shape,3),np.uint8),depth,depth*1.01)
    assert f.shape==(*shape,7) and np.isfinite(selection.predict(model,f)).all()
    checks['postcalibration_frozen_model_feature_dimensions_and_finite_inference']=True
    pc=json.loads((OUT/'postcalibration-001/run.json').read_text(encoding='utf-8'))
    fit=set(pc['config']['fitting_ids']);evaluation=set(pc['config']['evaluation_ids'])
    assert len(fit)==160 and len(evaluation)==635 and not fit&evaluation and fit|evaluation==set(ids)
    checks['postcalibration_fit160_and_eval635_disjoint']=True
    paired={}
    for b,z,key in [('baseline','taper_far3','AbsRel'),('uniform_far3','taper_far3','AbsRel'),
                    ('uniform_far3','taper_far3','far_AbsRel'),('uniform_far3','taper_far3','RMSE')]:
        paired[f'calibration:{b}->{z}:{key}']=pairs(OUT/'calibration-002'/f'{b}.csv',OUT/'calibration-002'/f'{z}.csv',key)
    for z in ['full_flip','closer_only','farther_only','benefit_after_cal']:
        paired['postcalibration:calibrated->'+z]=pairs(OUT/'postcalibration-001/calibrated.csv',OUT/'postcalibration-001'/f'{z}.csv')
    sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'tools/part3').glob('*.py')}
    for p in (ROOT/'tools/part2').glob('*.py'):sources[str(p.relative_to(ROOT))]=sha(p)
    checks['reused_source_sha256']=sources
    runs=[]
    for p in sorted(OUT.glob('*/run.json')):
        meta=json.loads(p.read_text(encoding='utf-8'));assert meta['status'] in ['completed','failed'],str(p)
        if meta['status']=='completed':
            result=p.with_name('result.json');assert result.exists()
            # Reject non-standard NaN/Infinity JSON rather than accepting Python's extensions.
            json.loads(result.read_text(encoding='utf-8'),parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))
        for relative,digest in meta.get('source_sha256',{}).items():
            source=Path(relative);saved=p.parent/'source_snapshot'/(source.parent.name+'_'+source.name)
            assert saved.exists() and sha(saved)==digest,(p,relative)
        runs.append(dict(name=meta['name'],status=meta['status']))
    checks['all_run_states_closed_and_source_snapshots_match']=runs
    result=dict(utc=stamp(),checks=checks,paired_descriptive_only=paired,
                test_rows_accessed=False,model_inference_or_large_training=False,
                caveat='These checks do not turn previously observed development data into independent final-test evidence.')
    dump(OUT/'validation.json',result);event('validation_completed',run_count=len(runs))
    print(json.dumps(dict(checks_passed=True,run_count=len(runs),paired=paired),indent=2),flush=True)

if __name__=='__main__':main()
