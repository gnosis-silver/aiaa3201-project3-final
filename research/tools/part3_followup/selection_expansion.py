"""Freeze a score-free flip-benefit rule on 160 development images, expand to 635."""
from core import *
from selection import prepare,features,fit_rule,predict,acceptance
KEEP=[1,2,3,4,5,7,8]
def main():
    m=manifest();prior=np.load(OUT/'selection-001/training_samples.npz')
    trainids=prior['ids'].tolist();trainset=set(trainids);fold=prior['fold'];x=prior['x_flip'][...,KEEP];y=prior['gain_flip']
    ids=m['development_ids'];train_groups={m['group_by_id'][str(i)] for i in trainids}
    folder,meta=start('selection-expansion-001','benefit_selection',dict(
        reason='nested160 selects flip benefit prediction, but full flip previously failed on795; cached635 flips discovered',
        fitting_ids=trainids,new_check_ids=[i for i in ids if i not in trainset],
        group_disjoint_check_ids=[i for i in ids if m['group_by_id'][str(i)] not in train_groups],
        features='same feature definitions, omit native score and score interaction',
        candidates='fixed harmonic flip; no new inference',selection='lambda/fraction from grouped OOF160, then freeze before635 GT evaluation',
        old_development_already_observed=True))
    try:
        configs=[(lam,frac) for lam in [1,10,100] for frac in [.1,.25,.5,1.]]
        choices={};oo={}
        for lam in [1,10,100]:
            pred=np.zeros_like(y)
            for f in sorted(set(fold)):
                fit=fold!=f;val=fold==f;model=fit_rule(x[fit].reshape(-1,len(KEEP)),y[fit].ravel(),'ridge',lam)
                pred[val]=predict(model,x[val])
            oo[lam]=pred
            for frac in [.1,.25,.5,1.]:
                choices[(lam,frac)]=float(np.mean([np.mean(acceptance(pred[n],frac)*y[n]) for n in range(len(trainids))]))
        lam,frac=max(choices,key=choices.get)
        final=fit_rule(x.reshape(-1,len(KEEP)),y.ravel(),'ridge',lam)
        # Freeze parameters to disk BEFORE reading additional635 RGB/depth rows.
        dump(folder/'frozen_rule.json',dict(model=final,fraction=frac,config_scores={str(k):v for k,v in choices.items()},freeze_utc=stamp()))
        models={int(f):fit_rule(x[fold!=f].reshape(-1,len(KEEP)),y[fold!=f].ravel(),'ridge',lam) for f in sorted(set(fold))}
        rec={};aux=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids)):
            prior_cache=OLD/'gpu-002/arrays'/f'{idx:04d}.npz'
            fl=np.load(prior_cache)['flip'] if idx in trainset else np.load(OLD/'local-full-001/flips'/f'{idx:04d}.npy')
            q=2/(1/p+1/fl);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
            gp=np.clip(np.hypot(cv2.Sobel(p,cv2.CV_32F,1,0)/8,cv2.Sobel(p,cv2.CV_32F,0,1)/8),0,2)
            gi=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
            delta=np.log(np.maximum(q,.001)/np.maximum(p,.001));a=np.minimum(np.abs(delta),2)
            feat=np.stack([a,np.clip(delta,-2,2),np.log(np.maximum(p,.001)),gp,gi,gp*a,gi*a],-1)
            f=int(m['fold_by_id'][str(idx)]);model=models[f] if idx in trainset else final
            score=predict(model,feat);accept=acceptance(score,frac);z=np.where(accept,q,p)
            group=m['group_by_id'][str(idx)];role='prior160' if idx in trainset else ('disjoint_group' if group not in train_groups else 'additional_same_group')
            for name,zz in [('baseline',p),('full_flip',q),('benefit_rule',z)]:
                rec.setdefault(name,[]).append(dict(id=idx,fold=f,role=role,group=group,**local_metrics(zz,g)))
            t=crop(g);valid=mask(t);be=np.abs(np.clip(crop(p),.001,10)-t)/np.maximum(t,.001);qe=np.abs(np.clip(crop(q),.001,10)-t)/np.maximum(t,.001)
            cov=float(np.mean(crop(accept)[valid]));am=crop(accept)&valid
            aux.append(dict(id=idx,role=role,acceptance=cov,random_same_area_expected_AbsRel=float(np.mean(be[valid]+cov*(qe[valid]-be[valid]))),
                accepted_harm_fraction=float(np.mean(qe[am]>be[am])) if am.any() else None))
            if n%100==0:print(json.dumps(dict(done=n+1,total=len(ids),frozen_lambda=lam,fraction=frac)),flush=True)
        summary={}
        for name,rr in rec.items():
            summary[name]={}
            for role in ['all795','prior160','additional635','disjoint_group','additional_same_group']:
                rs=[r for r in rr if role=='all795' or (role=='additional635' and r['role']!='prior160') or r['role']==role]
                s=aggregate(rs);s['group_AbsRel']=group_summary(rs);summary[name][role]=s
            csvout(folder/(name+'.csv'),rr)
        csvout(folder/'controls.csv',aux)
        finish(folder,meta,dict(summary=summary,lambda_=lam,fraction=frac,
            prior160_limit='OOF uses lambda selected on same160 OOF; exploratory, not nested final estimate',
            additional635_frozen_before_evaluation=True,group_disjoint_image_count=sum(r['role']=='disjoint_group' for r in aux),
            no_native_score_used=True,no_new_model_inference=True))
        print(json.dumps({k:{role:s['AbsRel'] for role,s in v.items()} for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
