"""Develop coherent-change protection on synthetic signals, then freeze for clip.

No test data or depth GT from the course clip exists or is used. Recipes are
selected from explicit synthetic fidelity/lag criteria, not lowest clip change.
"""
from __future__ import annotations
from core import *
import argparse
import cv2
from video_runtime import fuse, RECOMMENDED
from video_innovation_runtime import fuse_innovation
from video_response_verify import scenarios
from video_continue import SOURCE, flow_pair, independent_tracks, sample


def synthetic(config):
    result = {}
    for item in scenarios():
        truth, raw = item['truth'],item['observed']
        values = [raw[0].copy()]
        for t in range(1,len(raw)):
            visible=np.ones_like(raw[t],bool)
            if item['reset'] and t==16:visible[:]=False
            q=fuse_innovation(raw[t],values[-1],raw[t-1],visible,np.ones_like(raw[t]),**config)
            values.append(q)
        values=np.stack(values)
        e=np.abs(values-truth)
        result[item['name']]=dict(MAE=float(e.mean()),maximum_error=float(e.max()),
            max_change_from_current=float(np.abs(values-raw).max()))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='video-innovation-001');a=ap.parse_args()
    configs={f't{threshold}_s{sigma}':dict(threshold=threshold,sigma=sigma)
             for threshold in [.003,.006,.012,.024] for sigma in [3.,7.,15.]}
    folder,meta=start(a.name,'video',dict(configs=configs,
        selection='synthetic: ramp MAE<=.002; abrupt unflagged maximum<=.005; lowest static-noise MAE',
        clip='fixed70 with same original normalization; no clip metric used to choose',
        additional_input='previous raw prediction warped with same existing flow',
        no_test_or_course_GT=True))
    try:
        synth={name:synthetic(cfg) for name,cfg in configs.items()}
        allowed=[name for name,v in synth.items() if v['exact_ramp']['MAE']<=.002
                 and v['exact_jump_unflagged']['maximum_error']<=.005]
        if not allowed:raise AssertionError('No synthetic fidelity-feasible recipe')
        selected=min(allowed,key=lambda name:synth[name]['static_noisy']['MAE'])
        config=configs[selected]
        dump(folder/'synthetic_selection.json',dict(selected=selected,config=config,results=synth,
            selection_before_real_clip=True,synthetic_truth_for_development_only=True))
        cap=cv2.VideoCapture(str(SOURCE));frames=[]
        while True:
            ok,bgr=cap.read()
            if not ok:break
            frames.append(bgr)
        cap.release();assert len(frames)==70
        rows=[];summaries={};checks=[]
        for model in ['dav2','vda']:
            raw=np.load(OUT/'video-003'/f'{model}_raw.npy',mmap_mode='r',allow_pickle=False)
            bounded=np.load(OUT/'video-003'/f'{model}_bounded_edge003.npy',mmap_mode='r',allow_pickle=False)
            h,w=raw.shape[1:]
            gray=[cv2.cvtColor(cv2.resize(f,(w,h)),cv2.COLOR_BGR2GRAY) for f in frames]
            new=np.lib.format.open_memmap(folder/f'{model}_innovation.npy',mode='w+',dtype=np.float32,shape=raw.shape)
            new[0]=raw[0];prior=np.array(raw[0]);values={k:dict(lk=[],matte=[],edge=[],change=[],reset=[]) for k in ['raw','bounded','innovation']}
            for t in range(1,70):
                mx,my,visible,confidence=flow_pair(gray[t-1],gray[t])
                warp=lambda z:cv2.remap(z,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
                now=np.asarray(raw[t]);previous_raw=np.asarray(raw[t-1]);warped_raw=warp(previous_raw)
                out=fuse_innovation(now,warp(prior),warped_raw,visible,confidence,**config);new[t]=out
                pt,npt=independent_tracks(gray[t-1],gray[t]);grad=np.hypot(cv2.Sobel(now,cv2.CV_32F,1,0)/8,cv2.Sobel(now,cv2.CV_32F,0,1)/8);edge=grad>.03
                assert np.max(np.abs(out-now))<=.020001
                assert not edge.any() or np.max(np.abs(out-now)[edge])<=.003001
                assert np.array_equal(out[~visible],now[~visible])
                for name,q,prev in [('raw',now,previous_raw),('bounded',bounded[t],bounded[t-1]),('innovation',out,prior)]:
                    change=np.abs(q-now);v=values[name]
                    if len(pt):
                        first,second=sample(prev,pt),sample(q,npt)
                        v['lk'].extend(np.abs(first-second).tolist())
                        alpha=lambda d:1/(1+np.exp(np.clip((.55-d)/.03,-30,30)))
                        v['matte'].extend(np.abs(alpha(first)-alpha(second)).tolist())
                    v['edge'].append(float(change[edge].mean()) if edge.any() else 0.)
                    v['change'].append(float(change.mean()))
                    v['reset'].append(float(change[~visible].max()) if (~visible).any() else 0.)
                prior=out
                if t%20==0:print(json.dumps(dict(model=model,done=t+1,total=70)),flush=True)
            new.flush()
            summaries[model]={name:dict(independent_LK_track_L1=float(np.mean(v['lk'])),
                application_matte_LK_change=float(np.mean(v['matte'])),raw_edge_change=float(np.mean(v['edge'])),
                mean_change_from_raw=float(np.mean(v['change'])),maximum_unsupported_change=max(v['reset']))
                for name,v in values.items()}
            for name,v in summaries[model].items():rows.append(dict(model=model,method=name,**v))
            old=json.loads((OUT/'video-003/result.json').read_text(encoding='utf-8'))['summary'][model]
            for label,source in [('raw','raw'),('bounded','bounded_edge003')]:
                assert abs(summaries[model][label]['independent_LK_track_L1']-old[source]['independent_LK_track_L1'])<1e-10
            checks.append(dict(model=model,unchanged_diagnostics_reproduced=True,
                all70_finite=bool(np.isfinite(new).all()),hard_bounds_and_visibility=True))
        csvout(folder/'clip_diagnostics.csv',rows)
        model_path=OUT/'models/temporal_innovation.json'
        if model_path.exists():raise FileExistsError(model_path)
        dump(model_path,dict(config=config,base=RECOMMENDED,source=a.name,
            scope='synthetic fidelity-selected; fixed70 diagnostic; not depth accuracy proof',
            coordinate='same fixed relative inverse depth, not metres',
            additional_input='previous raw as well as previous fused prediction',
            limitation='true coherent change and coherent model-scale error are not distinguishable'))
        finish(folder,meta,dict(selected=selected,config=config,synthetic=synth[selected],
            summary=summaries,checks=checks,model=str(model_path.relative_to(ROOT)),
            no_test_access=True,no_real_clip_GT=True,
            interpretation='additional protection against coherent raw changes; '
              'cannot label suppressed clip variation as noise; no overall accuracy or visible-flicker claim'))
        print(json.dumps(dict(selected=selected,config=config,synthetic=synth[selected],summary=summaries),ensure_ascii=False),flush=True)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
