"""Optimize residual amplitude analytically, with nested family-grouped support selection."""
from dev_core import *
from stereo_complete import usable,complete,robust_alignment,propagate_residual,nearest_fill
from stereo_develop import family,metric
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration

FIELDS={'heat4000':dict(steps=4000),'heat10000':dict(steps=10000),'heat25000':dict(steps=25000),
        'gaussian20':dict(method='gaussian',sigma=20.),'gaussian40':dict(method='gaussian',sigma=40.),'gaussian80':dict(method='gaussian',sigma=80.)}
BASE=dict(balance=.5,huber=1.5,gradient=2.,iterations=12)

def fit_amplitude(data,scenes,field):
    if '_loss_grid' in data[scenes[0]]:
        values=np.mean([data[s]['_loss_grid'][field] for s in scenes],axis=0)
        return float(data[scenes[0]]['_amplitudes'][int(np.argmin(values))])
    ratios=[];weights=[]
    for s in scenes:
        z=data[s];r=z['fields'][field];m=z['holes']&(np.abs(r)>1e-5)
        ratios.append((z['gt'][m]-z['base'][m])/r[m]);weights.append(np.abs(r[m]).astype(float)/z['truth_count'])
    ratios=np.concatenate(ratios);weights=np.concatenate(weights);ix=np.argsort(ratios);c=np.cumsum(weights[ix]);a=float(ratios[ix[min(np.searchsorted(c,c[-1]/2),len(ix)-1)]])
    return float(np.clip(a,0,4))
def error(z,field,a):
    q=z['base']+a*z['fields'][field];q=np.where(usable(q,z['calib']),q,z['fallback'])
    return float(np.mean(np.abs(q[z['truth']]-z['gt'][z['truth']])))
def main():
    scenes=sorted(p.stem for p in (PILOTS/'stereo-002/arrays').glob('*.npz'))
    folder,meta=start('stereo-006','stereo',dict(scenes=scenes,fields=FIELDS,amplitude='dense0-4 grid step.05; actual deployment invalid-output fallback included. Analytical unbounded fit005 failed and retained.',
        nested_grouping='outer leave family out; inner leave family out chooses support field',new_model_training='small correction amplitude fitting, no foundation model training'))
    try:
        data={};source=ROOT/'sources/datasets/middlebury-pilot'
        for scene in scenes:
            a=np.load(PILOTS/'stereo-002/arrays'/f'{scene}.npz');d=a['sgbm'];rel=a['relative'];trust=a['trusted'].astype(bool);c=parse_middlebury_calibration(source/'data'/scene/'calib.txt')
            gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze();valid=usable(d,c);truth=np.isfinite(gt)&(gt>0)
            grad=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8);mono,_=robust_alignment(rel,d,trust&valid&(grad<2),c,BASE);base=np.where(valid,d,mono)
            rgb=cv2.cvtColor(cv2.imread(str(source/'data'/scene/'im0.png')),cv2.COLOR_BGR2RGB);anchors=trust&valid&(grad<2)
            baseconf=dict(steps=25000,strength=1.,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4)
            _,ri=propagate_residual(rgb,mono,d,anchors,baseconf,checkpoints=[4000,10000,25000]);raw_fields=ri['fields'];fields={}
            for name,conf in FIELDS.items():
                if name.startswith('heat'):field=raw_fields[conf['steps']]
                else:proposal,_=propagate_residual(rgb,mono,d,anchors,dict(baseconf,**conf));field=proposal-mono
                fields[name]=field.copy().astype(np.float32);fields[name][valid]=0
            fallback=nearest_fill(d,valid);data[scene]=dict(d=d,relative=rel,trusted=trust,calib=c,gt=gt,base=base,truth=truth,truth_count=int(truth.sum()),holes=truth&~valid,fields=fields,fallback=fallback)
            amplitudes=np.linspace(0,4,81);lossgrid={field:[error(data[scene],field,float(a)) for a in amplitudes] for field in FIELDS}
            data[scene].update(_loss_grid=lossgrid,_amplitudes=amplitudes)
            print(json.dumps(dict(stage='actual_fallback_loss_grid',scene=scene)),flush=True)
        families=sorted({family(s) for s in scenes});rows=[];chosen={};candidates=[]
        def select(train):
            cv={}
            for name in FIELDS:
                losses=[]
                for inner in sorted({family(s) for s in train}):
                    fit=[s for s in train if family(s)!=inner];val=[s for s in train if family(s)==inner];a=fit_amplitude(data,fit,name)
                    losses.extend(error(data[s],name,a) for s in val)
                cv[name]=float(np.mean(losses))
            return min(cv,key=cv.get),cv
        for outer in families:
            train=[s for s in scenes if family(s)!=outer];name,cv=select(train);amp=fit_amplitude(data,train,name);chosen[outer]=dict(field=name,amplitude=amp,inner_scores=cv)
            for s in scenes:
                if family(s)!=outer:continue
                z=data[s];q=(z['base']+amp*z['fields'][name]).astype(np.float32);q=np.where(usable(q,z['calib']),q,z['fallback'])
                rows.append(dict(scene=s,family=outer,variant='nested_recommended',field=name,amplitude=amp,**metric(q,z['gt'],z['calib'],z['d'])))
            print(json.dumps(dict(family=outer,field=name,amplitude=amp)),flush=True)
        name,cv=select(scenes);amp=fit_amplitude(data,scenes,name);config=dict(BASE,residual=dict(FIELDS[name],strength=amp,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4))
        for field in FIELDS:
            a=fit_amplitude(data,scenes,field);candidates.append(dict(field=field,all_development_amplitude=a,inner_family_CV=cv[field],all_development_MAE=float(np.mean([error(data[s],field,a) for s in scenes]))))
        (folder/'arrays').mkdir()
        for s,z in data.items():
            rgb=cv2.cvtColor(cv2.imread(str(source/'data'/s/'im0.png')),cv2.COLOR_BGR2RGB);q,info=complete(rgb,z['d'],z['relative'],z['trusted'],z['calib'],config)
            expected=z['base']+amp*z['fields'][name];expected=np.where(usable(expected,z['calib']),expected,z['fallback']);assert np.max(np.abs(q-expected))<2e-4,'cached field versus actual inference diverged'
            np.save(folder/'arrays'/f'{s}.npy',q)
            rows.append(dict(scene=s,family=family(s),variant='all_development_refit',field=name,amplitude=amp,**metric(q,z['gt'],z['calib'],z['d'])))
        csvout(folder/'per_scene.csv',rows);csvout(folder/'field_candidates.csv',candidates)
        summary={v:{k:float(np.mean([r[k] for r in rows if r['variant']==v])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']} for v in ['nested_recommended','all_development_refit']}
        dump(OUT/'models/stereo_recommended.json',dict(config=config,field=name,scope='all15 trainQ development fit, runtime noGT, originalvalid unchanged',selection=cv))
        finish(folder,meta,dict(summary=summary,chosen=chosen,final_field=name,final_amplitude=amp,config=config,candidates=candidates))
        print(json.dumps(dict(summary=summary,field=name,amplitude=amp),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
