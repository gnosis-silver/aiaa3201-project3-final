"""Final artifact, immutable input, method-invariant and timing audit."""
from dev_core import *
from depth_curve import apply_map
from focus_blur import render
from stereo_complete import usable,complete
import subprocess

def main():
    folder,meta=start('validation-001','validation',dict(scope='input integrity, complete final output blocks, deployed inference agreement, scientific invariants, method-only timing'))
    try:
        inp=json.loads((OUT/'input_manifest.json').read_text(encoding='utf-8'));ids=set(inp['development_ids']);assert len(ids)==795 and 451 in ids
        hashes={str(i):legacy.sha(legacy.BASELINE/'raw_predictions'/f'{i:04d}.npy') for i in ids};assert hashes==inp['prediction_sha256']
        assert legacy.sha(legacy.DATA)==inp['data_sha256'];assert legacy.sha(legacy.SPLITS)==inp['split_sha256']
        for run,file in [('calibration-004','recommended.csv'),('calibration-002','baseline.csv')]:
            rows=list(csv.DictReader((OUT/run/file).open()));assert len(rows)==795;assert {int(r['id']) for r in rows}==ids
            for row in rows:assert all(np.isfinite(float(row[k])) for k in ['AbsRel','RMSE','delta1'])
        app=list(csv.DictReader((OUT/'application-005/per_case.csv').open()))
        expected_variants={'naive','protected_old','soft_old','recommended','protection_only','sampling_only'}
        assert {r['variant'] for r in app}==expected_variants
        assert len(app)==795*2*len(expected_variants)
        for variant in {r['variant'] for r in app}:
            for sigma in ['8','16']:
                selected=[r for r in app if r['variant']==variant and int(float(r['sigma']))==int(sigma)];assert len(selected)==795 and {int(r['id']) for r in selected}==ids
        stereo=list(csv.DictReader((OUT/'stereo-006/per_scene.csv').open()))
        expected_scenes={p.stem for p in (PILOTS/'stereo-002/arrays').glob('*.npz')}
        assert len(expected_scenes)==15
        assert {p.stem for p in (OUT/'stereo-006/arrays').glob('*.npy')}==expected_scenes
        for variant in ['nested_recommended','all_development_refit']:
            rr=[r for r in stereo if r['variant']==variant];assert len(rr)==15;assert all(float(r['coverage'])==1 for r in rr)
            assert {r['scene'] for r in rr}==expected_scenes
        for path in (OUT/'stereo-006/arrays').glob('*.npy'):
            orig=np.load(PILOTS/'stereo-002/arrays'/f'{path.stem}.npz')['sgbm'];q=np.load(path);valid=np.isfinite(orig)&(orig>0)
            assert np.array_equal(q[valid],orig[valid]);assert np.isfinite(q).all()
        models={name:json.loads((OUT/'models'/name).read_text(encoding='utf-8')) for name in ['depth_recommended.json','depth_mean_focused.json','application_recommended.json','stereo_recommended.json']}
        ordered=np.linspace(.001,30,30000,dtype=np.float32)[None,:]
        for model in ['depth_recommended.json','depth_mean_focused.json']:
            q=apply_map(ordered,models[model]['model']);assert np.all(np.diff(q)>=0) and np.isfinite(q).all()
        cal=json.loads((OUT/'calibration-004/result.json').read_text(encoding='utf-8'))
        for item in cal['parameters'].values():assert (np.diff(apply_map(ordered,item['recommended']))>=0).all()
        reproduction=json.loads((OUT/'reproduction-003/result.json').read_text(encoding='utf-8'));assert reproduction['all_succeeded'] and reproduction['commands']==15
        tests=subprocess.run([sys.executable,str(ROOT/'tools/part3_development/test_invariants.py')],capture_output=True,text=True)
        (folder/'tests.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8');assert tests.returncode==0
        bytecode=subprocess.run([sys.executable,'-m','compileall','-q',str(ROOT/'tools/part3_development')],capture_output=True,text=True);assert bytecode.returncode==0,bytecode.stderr
        timings={}
        for idx,rgb,g,p in nyu_rows([353],True):
            image=rgb.astype(np.float32)/255;focus=float(np.quantile(crop(p),.35));config=models['application_recommended.json']['config']
            for name,fn,count in [('calibration',lambda:apply_map(p,models['depth_recommended.json']['model']),20),('application',lambda:render(image,p,focus,16,config),10)]:
                fn();elapsed=[]
                for _ in range(count):t=time.perf_counter();fn();elapsed.append(time.perf_counter()-t)
                timings[name]=dict(median_seconds=float(np.median(elapsed)),scope='method only, no base-model inference, no disk I/O',shape=list(p.shape))
        metadata=json.loads((OUT/'reproduction-003/Adirondack_completed.npy.json').read_text(encoding='utf-8'));timings['stereo']=dict(seconds=metadata['elapsed_seconds'],scope='method and input loading/hash overhead, cached SGBM and DAv2; not complete base-model pipeline')
        jsoncount=0
        for path in OUT.rglob('*.json'):
            json.loads(path.read_text(encoding='utf-8'),parse_constant=lambda value:(_ for _ in ()).throw(ValueError(value)));jsoncount+=1
        runs=[json.loads(p.read_text(encoding='utf-8')) for p in OUT.glob('*/run.json') if p.parent!=folder];assert not any(r['status']=='running' for r in runs)
        result=dict(prediction_hashes_unchanged=795,dataset_file_unchanged=True,split_file_unchanged=True,ID451_included=True,NYU_test_rows_decoded=False,formal_test_evaluated=False,
            expected_NYU_ids_complete=True,app_full795_all_variants_two_sigmas_complete=True,stereo15_complete_original_valid_unchanged=True,
            monotone_maps_verified=True,standalone_reproduction_commands=15,invariant_tests=7,source_compilation_passed=True,finite_JSON_files=jsoncount,
            timings=timings,completed_runs=sum(r['status']=='completed' for r in runs),failed_runs_preserved=[r['name'] for r in runs if r['status']=='failed'])
        finish(folder,meta,result);dump(OUT/'validation.json',result);print(json.dumps(result,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
