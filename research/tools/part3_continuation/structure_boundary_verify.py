"""Verify high-depth runtime bounds and scored-array equivalence after hardening."""
from core import *
import argparse
import types
import h5py
import subprocess
from structure_refine import inference
from structure_continue import structure_candidates


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='structure-boundary-validation-002');a=ap.parse_args()
    source=OUT/'structure-005/source_snapshot/part3_continuation_structure_continue.py'
    old=types.ModuleType('saved_structure005');exec(compile(source.read_text(encoding='utf-8'),str(source),'exec'),old.__dict__)
    spec=json.loads((OUT/'models/structure_recommended.json').read_text(encoding='utf-8'))['config']
    m=manifest();ids=m['development_ids'];legacy.assert_development(ids)
    folder,meta=start(a.name,'structure',dict(purpose='remove hidden 20m input clamp; assert same scored arrays as005 and valid runtime bounds',
        ids=ids,old_implementation_sha256=sha(source),no_GT_read=True,no_refit=True))
    try:
        def apply_saved(rgb,p,rel):
            v,_=old.structure_candidates(rgb,p,rel,None,radii=[spec['radius']],sharpness=spec['sharpness'],
                limit=spec['limit'],endpoint_sigma=spec['endpoint_sigma'],gates=[spec['gate']],strengths=[spec['strength']],bilateral=False)
            return next(iter(v.values()))
        yy,xx=np.indices((480,640),dtype=np.float32)
        p=(15+20/(1+np.exp(np.clip(-(xx-320)/2,-30,30)))).astype(np.float32)
        rel=(-np.log(p)).astype(np.float32);rgb=np.repeat(np.uint8(xx>=320)[...,None]*255,3,axis=2)
        q=inference(rgb,p,rel,spec);oldq=apply_saved(rgb,p,rel)
        log_bound=spec['limit']*spec['strength']+3e-6
        assert np.max(np.abs(np.log(q/p)))<=log_bound
        summary=dict(synthetic_depth_range=[float(p.min()),float(p.max())],
            synthetic_max_log_change=float(np.max(np.abs(np.log(q/p)))),
            old_synthetic_max_log_change=float(np.max(np.abs(np.log(oldq/p)))),
            allowed_log_change=log_bound,clipped_scored_arrays_equal=0,raw_arrays_equal=0,
            images=0,maximum_original_depth=0.,no_GT_read=True,no_test_image_or_GT_read=True,
            science_recalculation_required=False,scored_max_difference=0.)
        rows=[]
        extra=OUT/'structure-infer-dav2-001/relative'
        with h5py.File(legacy.DATA,'r') as f:
            for n,idx in enumerate(ids):
                p=legacy.pred(idx);rgb=f['images'][idx].transpose(2,1,0)
                rel_path=previous.PILOTS/'dav2-001/arrays'/f'{idx:04d}.npy'
                rel=np.load(rel_path if rel_path.exists() else extra/f'{idx:04d}.npy')
                q=inference(rgb,p,rel,spec);oldq=apply_saved(rgb,p,rel)
                equal=np.array_equal(np.clip(q,.001,10),np.clip(oldq,.001,10))
                summary['science_recalculation_required']|=not equal
                summary['scored_max_difference']=max(summary['scored_max_difference'],
                    float(np.max(np.abs(np.clip(q,.001,10)-np.clip(oldq,.001,10)))))
                change=float(np.max(np.abs(np.log(q/p))))
                assert change<=log_bound
                rows.append(dict(id=idx,old_max_m=float(p.max()),raw_equal=np.array_equal(q,oldq),
                    scored_equal=equal,max_log_change=change))
                summary['images']+=1;summary['clipped_scored_arrays_equal']+=int(equal)
                summary['raw_arrays_equal']+=int(np.array_equal(q,oldq))
                summary['maximum_original_depth']=max(summary['maximum_original_depth'],float(p.max()))
                if n==0:
                    import cv2
                    inputs=folder/'inputs';inputs.mkdir()
                    cv2.imwrite(str(inputs/'rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    np.save(inputs/'depth.npy',p);np.save(inputs/'relative.npy',rel)
                    dest=folder/'cli_depth.npy'
                    cmd=[sys.executable,str(Path(__file__).parent/'run.py'),'structure','--rgb',str(inputs/'rgb.png'),
                        '--depth',str(inputs/'depth.npy'),'--relative',str(inputs/'relative.npy'),'--output',str(dest)]
                    run=subprocess.run(cmd,capture_output=True,text=True)
                    assert run.returncode==0 and np.array_equal(np.load(dest),q)
                    digest=sha(dest);run2=subprocess.run(cmd,capture_output=True,text=True)
                    assert run2.returncode!=0 and sha(dest)==digest
                    summary.update(CLI_API_identical=True,CLI_refuses_overwrite=True)
                if n%100==0:print(json.dumps(dict(done=n+1,total=len(ids))),flush=True)
        csvout(folder/'per_image.csv',rows)
        finish(folder,meta,summary);print(json.dumps(summary),flush=True)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
