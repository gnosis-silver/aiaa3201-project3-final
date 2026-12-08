"""Efficient large-support search and edge-constraint ablation, full15 trainQ."""
from dev_core import *
from stereo_complete import usable,robust_alignment,propagate_residual,nearest_fill
from stereo_develop import metric,family
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration

def main():
    steps=[1500,4000,10000,25000];strengths=[.75,1.,1.25,1.5,1.75,2.]
    configs={f'heat_n{n}_s{s}':dict(steps=n,strength=s,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4) for n in steps for s in strengths}
    configs.update({f'gauss{sig}_s{s}':dict(method='gaussian',sigma=sig,strength=s,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4) for sig in [20.,40.,80.] for s in [1.,1.5]})
    scenes=sorted(p.stem for p in (PILOTS/'stereo-002/arrays').glob('*.npz'))
    folder,meta=start('stereo-004','stereo',dict(scenes=scenes,steps=steps,strengths=strengths,configs=configs,reason='prior optimum remained at largest support; efficiently check plateau and edge ablation',grouping='leave scene family out'))
    try:
        rows=[];(folder/'arrays').mkdir();fits=[]
        for scene in scenes:
            source=ROOT/'sources/datasets/middlebury-pilot';data=source/'data'/scene
            a=np.load(PILOTS/'stereo-002/arrays'/f'{scene}.npz');d=a['sgbm'];rel=a['relative'];trusted=a['trusted'].astype(bool);calib=parse_middlebury_calibration(data/'calib.txt')
            gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze();rgb=cv2.cvtColor(cv2.imread(str(data/'im0.png')),cv2.COLOR_BGR2RGB);valid=usable(d,calib)
            gradient=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8);anchors=trusted&valid&(gradient<2)
            mono,fit=robust_alignment(rel,d,anchors,calib,dict(balance=.5,huber=1.5,iterations=12));assert mono is not None
            t=time.perf_counter();_,info=propagate_residual(rgb,mono,d,anchors,configs['heat_n25000_s1.0'],checkpoints=steps);fields=info.pop('fields');fits.append(dict(scene=scene,**fit,**info))
            vv={'old_mono':np.where(valid,d,a['proposed']),'balanced_anchor':np.where(valid,d,mono)}
            for name,conf in configs.items():
                if name.startswith('heat'):proposal=mono+conf['strength']*fields[conf['steps']]
                else:proposal,_=propagate_residual(rgb,mono,d,anchors,conf)
                bad=~usable(proposal,calib);proposal=np.where(bad,nearest_fill(d,valid),proposal) if bad.any() else proposal
                q=np.where(valid,d,proposal).astype(np.float32);assert np.array_equal(q[valid],d[valid]);vv[name]=q
            for name,q in vv.items():rows.append(dict(scene=scene,family=family(scene),variant=name,**metric(q,gt,calib,d)))
            np.savez_compressed(folder/'arrays'/f'{scene}.npz',**{k:v for k,v in vv.items() if k.startswith('heat') or k.startswith('gauss')})
            print(json.dumps(dict(scene=scene,seconds=time.perf_counter()-t)),flush=True)
        csvout(folder/'per_scene.csv',rows);dump(folder/'fits.json',fits)
        summary={name:{k:float(np.mean([r[k] for r in rows if r['variant']==name])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px']} for name in ['old_mono','balanced_anchor',*configs]}
        choices={};cv=[]
        for fam in sorted({family(s) for s in scenes}):
            scores={k:float(np.mean([r['MAE_px'] for r in rows if r['variant']==k and r['family']!=fam])) for k in ['old_mono','balanced_anchor',*configs]}
            chosen=min(scores,key=scores.get);choices[fam]=chosen;cv.extend(dict(r,selected=chosen,variant='leave_family_out') for r in rows if r['variant']==chosen and r['family']==fam)
        summary['leave_family_out']={k:float(np.mean([r[k] for r in cv])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px']}
        csvout(folder/'leave_family_out.csv',cv);best=min(configs,key=lambda n:summary[n]['MAE_px'])
        dump(folder/'selection.json',dict(selected=best,config=dict(balance=.5,huber=1.5,gradient=2.,iterations=12,residual=configs[best]),leave_family_out=choices))
        finish(folder,meta,dict(summary=summary,selected=best,leave_family_out=choices,original_valid_unchanged=True))
        print(json.dumps(dict(best=best,summary=summary),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
