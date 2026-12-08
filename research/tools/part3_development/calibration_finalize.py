"""Nested damage-aware selection and saved inference-ready calibration curves."""
from dev_core import *
from depth_curve import fit_curve,apply_map,sample_apply
from calibration_develop import FINE

def score(p,g,model):
    q=sample_apply(p,model);raw=np.mean(np.abs(np.clip(p,.001,10)-g)/g,axis=1);loss=np.mean(np.abs(q-g)/g,axis=1)
    far=g>=4;counts=far.sum(1);fe=np.divide((np.abs(q-g)/g*far).sum(1),counts,out=np.full(len(g),np.nan),where=counts>0)
    return loss,fe,np.maximum(loss-raw-.02,0)

def main():
    weights=[.3,.5,1.,2.,4.];tols=[0.,.015];penalty=.75
    folder,meta=start('calibration-004','calibration',dict(source='calibration003 samples4096',weights=weights,fit_tolerances=tols,outer_folds=5,inner_group_selection=True,
        selection_objective='mean AbsRel + .75 * mean positive(per-image AbsRel increase minus .02), far <=raw*1.03',bins=3200,secondary_MSE=.015))
    try:
        source=OUT/'calibration-003/samples.npz';a=np.load(source);ps=a['p'];gs=a['g'];ids=a['ids'];fold=a['fold'];legacy.assert_development(ids)
        source_models=json.loads((OUT/'calibration-003/result.json').read_text())['parameters'];params={};choices=[];optim=[]
        def select(train,outer_label):
            candidates={};basefar=[]
            for inner in sorted(set(fold[train])):
                fit=train&(fold!=inner);val=train&(fold==inner)
                _,bf,_=score(ps[val],gs[val],dict(kind='identity'));basefar.extend(bf[np.isfinite(bf)].tolist())
                for weight in weights:
                    for tol in tols:
                        model,info=fit_curve(ps[fit],gs[fit],FINE,tolerance=tol,smooth=.003,mse_weight=.015,bins=3200,harm_weight=weight)
                        loss,far,harm=score(ps[val],gs[val],model);candidates.setdefault((weight,tol),[]).append((loss,far,harm));optim.append(dict(outer=outer_label,inner=int(inner),weight=weight,tolerance=tol,**info))
                print(json.dumps(dict(stage='selection',outer=outer_label,inner=int(inner))),flush=True)
            rows=[]
            for key,vv in candidates.items():
                loss=np.concatenate([v[0] for v in vv]);far=np.concatenate([v[1] for v in vv]);harm=np.concatenate([v[2] for v in vv])
                rows.append(dict(weight=key[0],tolerance=key[1],AbsRel=float(loss.mean()),far=float(np.nanmean(far)),harm=float(harm.mean()),objective=float(loss.mean()+penalty*harm.mean())))
            allowed=[r for r in rows if r['far']<=np.mean(basefar)*1.03]
            if not allowed:raise RuntimeError('no risk-aware model meets inner far bound; expand reserved margin rather than force output')
            best=min(allowed,key=lambda r:r['objective']);choices.extend(dict(outer=outer_label,**r) for r in rows);return best
        for outer in range(5):
            train=fold!=outer;best=select(train,outer);model,info=fit_curve(ps[train],gs[train],FINE,tolerance=best['tolerance'],smooth=.003,mse_weight=.015,bins=3200,harm_weight=best['weight'])
            params[str(outer)]=dict(recommended=model,chosen=best);optim.append(dict(outer=outer,inner='refit',**info));dump(folder/'parameters_partial.json',params)
        records=[]
        for n,(idx,_,g,p) in enumerate(nyu_rows(ids)):
            f=int(fold[n]);q=apply_map(p,params[str(f)]['recommended']);records.append(dict(id=int(idx),fold=f,**metrics(q,g)))
            if n%100==0:print(json.dumps(dict(stage='evaluate',done=n+1)),flush=True)
        base=list(csv.DictReader((OUT/'calibration-002/baseline.csv').open()));delta=np.array([r['AbsRel'] for r in records])-np.array([float(r['AbsRel']) for r in base]);summary=summarize_rows(records)
        summary.update(improved_images=int((delta<0).sum()),worsened_images=int((delta>0).sum()),p95_change=float(np.quantile(delta,.95)),worst_change=float(delta.max()),mean_harm_excess02=float(np.maximum(delta-.02,0).mean()))
        csvout(folder/'recommended.csv',records);csvout(folder/'inner_choices.csv',choices)
        best=select(np.ones(len(ids),bool),'all_development');model,info=fit_curve(ps,gs,FINE,tolerance=best['tolerance'],smooth=.003,mse_weight=.015,bins=3200,harm_weight=best['weight'])
        models=OUT/'models';models.mkdir(exist_ok=True);dump(models/'depth_recommended.json',dict(model=model,selected=best,fit=info,fit_ids=ids,scope='fit all795 development; runtime noGT; NOT final test evaluated'))
        # Also provide the explicitly labeled mean-focused variant, same fixed mapping interface.
        mean_model,mean_info=fit_curve(ps,gs,FINE,tolerance=.015,smooth=.003,mse_weight=.015,bins=3200,harm_weight=0.)
        dump(models/'depth_mean_focused.json',dict(model=mean_model,fit=mean_info,scope='mean-focused alternative; larger image-harm tails; development fitted'))
        dump(folder/'optimization.json',optim);finish(folder,meta,dict(summary=summary,parameters=params,all_development_selection=best,deployment_model='models/depth_recommended.json',no_test_access=True))
        print(json.dumps(dict(summary=summary,selected=best),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
