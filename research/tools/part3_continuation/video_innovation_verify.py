"""Fixed refinement stress audit, source parity and dataset-free CLI replay."""
from __future__ import annotations
from core import *
import argparse
import cv2
import subprocess
import importlib.util
from video_runtime import fuse,RECOMMENDED
from video_innovation_runtime import fuse_innovation


def stress(config):
    rng=np.random.default_rng(808320112)
    h,w,t=56,88,36
    yy,xx=np.indices((h,w),dtype=np.float32)
    base=.4+.04*xx/w+.03*yy/h
    signals={}
    for noise in [.03,.06,.12]:
        truth=np.repeat(base[None],t,axis=0)
        obs=np.stack([base+cv2.GaussianBlur(rng.normal(0,noise,(h,w)).astype(np.float32),(5,5),.8) for _ in range(t)])
        signals[f'noise{noise}']=(truth,obs)
    for rate in [-.016,-.008,-.004,.002,.004,.008,.016]:
        truth=np.stack([base+rate*i for i in range(t)])
        signals[f'exact_ramp{rate}']=(truth,truth)
    # A whole-image prediction error has the same observable coherent shift
    # as true motion. This deliberately exposes the information limitation.
    truth=np.repeat(base[None],t,axis=0)
    obs=np.stack([base+.025*np.sin(i*.55) for i in range(t)])
    signals['coherent_model_error']=(truth,obs)
    rows=[]
    for name,(truth,raw) in signals.items():
        for method in ['raw','weak','bounded','innovation']:
            outputs=[raw[0]]
            for i in range(1,t):
                if method=='raw':q=raw[i]
                elif method=='innovation':q=fuse_innovation(raw[i],outputs[-1],raw[i-1],
                    np.ones((h,w),bool),np.ones((h,w),np.float32),**config)
                else:q=fuse(raw[i],outputs[-1],np.ones((h,w),bool),np.ones((h,w),np.float32),
                    RECOMMENDED if method=='bounded' else dict(weight=.1))
                outputs.append(q)
            outputs=np.stack(outputs)
            rows.append(dict(scenario=name,method=method,MAE=float(np.abs(outputs-truth).mean()),
                max_current_change=float(np.abs(outputs-raw).max())))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='video-innovation-validation-001');a=ap.parse_args()
    source=OUT/'video-innovation-001';model=json.loads((OUT/'models/temporal_innovation.json').read_text(encoding='utf-8'))
    config=model['config']
    folder,meta=start(a.name,'root',dict(source='video-innovation-001',new_stress_seed=808320112,
        no_retuning=True,no_course_dataset_access=True))
    try:
        rows=stress(config);csvout(folder/'synthetic_audit.csv',rows)
        r={(v['scenario'],v['method']):v for v in rows}
        checks={}
        # Verify evaluated function equals current extended CLI implementation.
        oldpath=source/'source_snapshot/part3_continuation_video_innovation_runtime.py'
        spec=importlib.util.spec_from_file_location('innovation_evaluated',oldpath)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        rng=np.random.default_rng(815);cur=rng.random((42,68),dtype=np.float32)
        prev=rng.random(cur.shape,dtype=np.float32);pr=cur+.01
        vis=rng.random(cur.shape)>.2;conf=rng.random(cur.shape,dtype=np.float32)
        expected=fuse_innovation(cur,prev,pr,vis,conf,**config)
        checks['evaluated_snapshot_and_current_API_exact']=np.array_equal(expected,old.fuse_innovation(cur,prev,pr,vis,conf,**config))
        checks['unsupported_unchanged']=np.array_equal(expected[~vis],cur[~vis])
        checks['zero_confidence_unchanged']=np.array_equal(cur,fuse_innovation(cur,prev,pr,vis,np.zeros_like(cur),**config))
        checks['stationary_unchanged']=np.array_equal(cur,fuse_innovation(cur,cur,cur,vis,conf,**config))
        inp=folder/'inputs';inp.mkdir()
        for name,value in dict(current=cur,warped_fused=prev,warped_raw=pr,visible=vis,confidence=conf).items():np.save(inp/f'{name}.npy',value)
        out=folder/'result.npy'
        cmd=[sys.executable,str(Path(__file__).with_name('video_innovation_runtime.py'))]
        for name in ['current','warped_fused','warped_raw','visible','confidence']:cmd+=['--'+name.replace('_','-'),str(inp/f'{name}.npy')]
        cmd+=['--model',str(OUT/'models/temporal_innovation.json'),'--output',str(out)]
        run=subprocess.run(cmd,capture_output=True,text=True);(folder/'cli.log').write_text(run.stdout+run.stderr,encoding='utf-8')
        checks['CLI_exact']=run.returncode==0 and np.array_equal(expected,np.load(out))
        fingerprint=sha(out);again=subprocess.run(cmd,capture_output=True,text=True)
        checks['CLI_refuses_overwrite']=again.returncode!=0 and fingerprint==sha(out)
        checks['all_new_noise_levels_reduced']=all(r[(f'noise{v}','innovation')]['MAE']<r[(f'noise{v}','raw')]['MAE'] for v in [.03,.06,.12])
        checks['all_exact_ramps_less_lag_than_bounded']=all(r[(name,'innovation')]['MAE']<r[(name,'bounded')]['MAE'] for name,method in r if method=='raw' and name.startswith('exact_ramp'))
        checks['all_synthetic_hard_bounds']=all(v['max_current_change']<=.020001 for v in rows if v['method']=='innovation')
        assert all(checks.values())
        inputs={str(p.relative_to(ROOT)):sha(p) for p in [
            source/'result.json',source/'synthetic_selection.json',OUT/'models/temporal_innovation.json',
            *[OUT/'video-003'/f'{method}_{variant}.npy' for method in ['dav2','vda'] for variant in ['raw','bounded_edge003']]]}
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
        names=['noise0.06','exact_ramp0.008','coherent_model_error'];labels=['Raw','Weak fixed','Bounded','Innovation']
        for ax,name in zip(axes,names):
            vv=[r[(name,k)]['MAE'] for k in ['raw','weak','bounded','innovation']]
            ax.bar(labels,vv,color=['.5','#e69f00','#0072b2','#009e73'])
            ax.set_title(name.replace('_',' '));ax.set_ylabel('MAE to known synthetic signal');ax.tick_params(axis='x',rotation=20)
        fig.suptitle('New synthetic cases, frozen refinement: real-change protection has a cost')
        fig.savefig(folder/'stress.png',dpi=150);fig.savefig(folder/'stress.svg');plt.close(fig)
        finish(folder,meta,dict(checks=checks,synthetic_rows=rows,input_sha256=inputs,
            limitation='Refinement treats coherent model error as real change; '
                'frozen alternate option, not universal best. No real-video depthGT used.'))
        print(json.dumps(dict(checks=checks,coherent_error={k:r[('coherent_model_error',k)]['MAE'] for k in ['raw','weak','bounded','innovation']})),flush=True)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
