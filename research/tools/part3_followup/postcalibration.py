"""Does correction-benefit selection add value after removing global scale bias?"""
from core import *
from selection import fit_rule,predict
import importlib.util
# core also exposes the older pilot directory. Bind this dependency by file,
# because both rounds have a module named calibration.py.
_spec=importlib.util.spec_from_file_location('followup_calibration',Path(__file__).with_name('calibration.py'))
_calibration=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_calibration)
fit_scale=_calibration.fit_scale
def feature(rgb,p,q):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    gp=np.clip(np.hypot(cv2.Sobel(p,cv2.CV_32F,1,0)/8,cv2.Sobel(p,cv2.CV_32F,0,1)/8),0,2)
    gi=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
    delta=np.log(np.maximum(q,.001)/np.maximum(p,.001));a=np.minimum(np.abs(delta),2)
    return np.stack([a,np.clip(delta,-2,2),np.log(np.maximum(p,.001)),gp,gi,gp*a,gi*a],-1)
def main():
    m=manifest();prior=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids']));train=set(prior)
    groups={m['group_by_id'][str(i)] for i in prior};extra=[i for i in m['development_ids'] if i not in train]
    folder,meta=start('postcalibration-001','benefit_selection',dict(reason='closer-only wins over learned raw selector; separate scale-bias correction from local improvement',
        fitting_ids=prior,evaluation_ids=extra,global_scale_fit='only160, fixed before635',ridge_lambda=100,acceptance='estimated_gain>0',
        no_hyperparameter_search=True,not_untouched_final_test=True))
    try:
        rng=np.random.default_rng(SEED);positions={};ps=[];gs=[]
        for idx,_,g,p in nyu_rows(prior,False):
            valid=np.flatnonzero(mask(crop(g)));sel=rng.choice(valid,1024,replace=False);positions[idx]=sel
            ps.append(crop(p).ravel()[sel]);gs.append(crop(g).ravel()[sel])
        a=fit_scale(np.stack(ps),np.stack(gs));xx=[];yy=[]
        for idx,rgb,g,p in nyu_rows(prior):
            fl=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['flip'];q=(2/(1/p+1/fl)*a).astype(np.float32);p=(p*a).astype(np.float32)
            sel=positions[idx];t=crop(g).ravel()[sel];bp=np.clip(crop(p).ravel()[sel],.001,10);qp=np.clip(crop(q).ravel()[sel],.001,10)
            xx.append(crop(feature(rgb,p,q)).reshape(-1,7)[sel]);yy.append(np.abs(bp-t)/t-np.abs(qp-t)/t)
        model=fit_rule(np.concatenate(xx),np.concatenate(yy),'ridge',100)
        dump(folder/'frozen_rule.json',dict(scale=a,model=model,freeze_utc=stamp(),training_images=160))
        rec={};aux=[]
        for n,(idx,rgb,g,raw) in enumerate(nyu_rows(extra)):
            fl=np.load(OLD/'local-full-001/flips'/f'{idx:04d}.npy');q=(2/(1/raw+1/fl)*a).astype(np.float32);p=(raw*a).astype(np.float32)
            s=predict(model,feature(rgb,p,q));accept=s>0
            vv=dict(raw=raw,calibrated=p,full_flip=q,closer_only=np.minimum(p,q),farther_only=np.maximum(p,q),benefit_after_cal=np.where(accept,q,p))
            role='disjoint_group' if m['group_by_id'][str(idx)] not in groups else 'same_group'
            for name,z in vv.items():rec.setdefault(name,[]).append(dict(id=idx,role=role,**local_metrics(z,g)))
            aux.append(dict(id=idx,role=role,acceptance=float(np.mean(crop(accept)))))
            if n%100==0:print(json.dumps(dict(done=n+1,total=635,scale=a)),flush=True)
        summary={}
        for name,rr in rec.items():
            summary[name]={}
            for role in ['all635','disjoint_group','same_group']:
                rs=rr if role=='all635' else [r for r in rr if r['role']==role];s=aggregate(rs);s['groups']=group_summary(rs);summary[name][role]=s
            csvout(folder/(name+'.csv'),rr)
        csvout(folder/'acceptance.csv',aux)
        finish(folder,meta,dict(summary=summary,scale=a,freeze_before635_evaluation=True,no_new_inference=True))
        print(json.dumps({k:{role:s['AbsRel'] for role,s in v.items()} for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
