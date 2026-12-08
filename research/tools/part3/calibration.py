"""Grouped exploratory calibration; no test option or test data access."""
from __future__ import annotations
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from common import *
def loss(a,p,g):return float(np.mean(np.abs(np.clip(a*p,.001,10)-g)/g))
def scalar(p,g):
    grid=np.linspace(.65,1.35,29);values=[loss(a,p,g) for a in grid];k=int(np.argmin(values))
    fit=minimize_scalar(lambda a:loss(a,p,g),bounds=(grid[max(k-1,0)],grid[min(k+1,len(grid)-1)]),method='bounded',options={'xatol':.0005})
    return min([(grid[k],values[k]),(float(fit.x),float(fit.fun))],key=lambda x:x[1])[0]
def features(p):
    a=crop(p).ravel();q=np.quantile(np.maximum(a,.001),[.1,.25,.5,.75,.9])
    return np.array([*np.log(q[[0,2,4]]),np.log(q[3]/q[1]),float(np.mean(a<2)),float(np.mean(a>4))])
def weighted_median_scale(p,g):
    ratio=g/p;weight=p/g;order=np.argsort(ratio);c=np.cumsum(weight[order]);return float(np.clip(ratio[order[np.searchsorted(c,c[-1]/2)]],.65,1.35))
def ridge_fit(x,y,lam):
    mean=x.mean(0);std=np.maximum(x.std(0),1e-6);z=np.column_stack([np.ones(len(x)),(x-mean)/std]);reg=np.eye(z.shape[1])*lam;reg[0,0]=0
    return mean,std,np.linalg.solve(z.T@z+reg,z.T@y)
def ridge_predict(model,x):
    mean,std,beta=model;z=np.column_stack([np.ones(len(x)),(x-mean)/std]);return np.clip(np.exp(z@beta),.65,1.35)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='calibration-001');ap.add_argument('--pixels',type=int,default=2048);ap.add_argument('--refined',action='store_true');args=ap.parse_args()
    m=manifest();ids=m['development_ids'];fold=np.array([m['fold_by_id'][str(i)] for i in ids]);rng=np.random.default_rng(SEED)
    folder,meta=start_run(args.name,['A1','A2','B1'],{'sample_pixels_per_image':args.pixels,'outer_folds':5,'grouping':m['group_rule'],'all_fitting_pixels_development_only':True})
    pp=[];gg=[];xx=[]
    for idx,rgb,g,p in rows(ids):
        v=valid_gt(crop(g));pv=crop(p)[v].astype(np.float64);gv=crop(g)[v].astype(np.float64)
        sel=rng.choice(len(pv),args.pixels,replace=len(pv)<args.pixels);pp.append(pv[sel]);gg.append(gv[sel]);xx.append(features(p))
    pp=np.array(pp);gg=np.array(gg);xx=np.array(xx);target=np.array([np.log(weighted_median_scale(p,g)) for p,g in zip(pp,gg)])
    methods=['baseline','mse_scale','absrel_scale','power_scale','image_scale']
    if args.refined:methods+=['piecewise_scale','image_scale_small']
    parameters={};pred_params={};records={method:[] for method in methods}
    for f in range(5):
        train=fold!=f;p=pp[train];g=gg[train]
        mse=float(np.mean(p*g)/np.mean(p*p));abs_a=scalar(p,g)
        bs=[.9,.925,.95,.975,1.,1.025,1.05,1.075,1.1] if args.refined else [.75,.875,1.,1.125,1.25];power=[]
        for b in bs:
            q=3*np.power(p/3,b);a=scalar(q,g);power.append((loss(a,q,g),a,b))
        best=min(power)
        if best[2] in (bs[0],bs[-1]):
            b=.60 if best[2]==bs[0] else 1.4;q=3*np.power(p/3,b);a=scalar(q,g);power.append((loss(a,q,g),a,b));best=min(power)
        lambdas=[.1,1.,10.,100.,1000.] if args.refined else [.1,1.,10.,100.];cv={}
        for lam in lambdas:
            costs=[]
            for inner in sorted(set(fold[train])):
                fit=train&(fold!=inner);val=train&(fold==inner)
                model=ridge_fit(xx[fit],target[fit],lam);aa=ridge_predict(model,xx[val])
                costs.append(loss(aa[:,None],pp[val],gg[val]))
            cv[lam]=float(np.mean(costs))
        lam=min(cv,key=cv.get);model=ridge_fit(xx[train],target[train],lam);adaptive=ridge_predict(model,xx)
        parameters[f]={'mse_scale':mse,'absrel_scale':abs_a,'power_scale':{'a':best[1],'b':best[2],'fit_AbsRel':best[0]},'power_candidates':power,
                       'image_scale':{'lambda':lam,'inner_cv':cv,'mean':model[0].tolist(),'std':model[1].tolist(),'beta':model[2].tolist()}}
        if args.refined:
            piece=[]
            for bl in [.9,1.,1.1]:
                for bh in [.9,1.,1.1]:
                    q=3*np.where(p<3,np.power(p/3,bl),np.power(p/3,bh));a=scalar(q,g);piece.append((loss(a,q,g),a,bl,bh))
            bp=min(piece);smallx=xx[:,[1,3]];smallcv={}
            for sl in [1.,10.,100.,1000.]:
                costs=[]
                for inner in sorted(set(fold[train])):
                    fit=train&(fold!=inner);val=train&(fold==inner);sm=ridge_fit(smallx[fit],target[fit],sl);aa=ridge_predict(sm,smallx[val]);costs.append(loss(aa[:,None],pp[val],gg[val]))
                smallcv[sl]=float(np.mean(costs))
            sl=min(smallcv,key=smallcv.get);small=ridge_predict(ridge_fit(smallx[train],target[train],sl),smallx)
            parameters[f]['piecewise_candidates']=piece;parameters[f]['selected_piecewise']=bp;parameters[f]['small_feature_cv']=smallcv
        for n in np.flatnonzero(fold==f):
            param=(mse,abs_a,best[1],best[2],float(adaptive[n]))
            if args.refined:param+=(*bp[1:],float(small[n]))
            pred_params[ids[n]]=param
        print(json.dumps({'fold':f,'mse':mse,'absrel':abs_a,'power':best,'adaptive_lambda':lam}),flush=True)
    for idx,rgb,g,p in rows(ids):
        mse,a,pa,b,ad=pred_params[idx][:5];versions=[p,p*mse,p*a,3*pa*np.power(p/3,b),p*ad]
        if args.refined:
            aa,bl,bh,small=pred_params[idx][5:];versions+=[3*aa*np.where(p<3,np.power(p/3,bl),np.power(p/3,bh)),p*small]
        for name,q in zip(methods,versions):records[name].append({'id':idx,'fold':m['fold_by_id'][str(idx)],**diagnostics(q,g)})
    summaries={name:aggregate(value) for name,value in records.items()};base=np.array([x['AbsRel'] for x in records['baseline']])
    for name in methods:
        summaries[name]['improved_images_vs_baseline']=int(np.sum(np.array([x['AbsRel'] for x in records[name]])<base))
        summaries[name]['fold_AbsRel']=[aggregate([x for x in records[name] if x['fold']==f])['AbsRel'] for f in range(5)]
        write_csv(folder/f'{name}.csv',records[name])
    expected=json.loads((BASELINE/'run.json').read_text())['summary']
    assert abs(summaries['baseline']['AbsRel']-expected['AbsRel'])<1e-8
    result={'scope':'exploratory grouped development CV; not final test or significance proof','summaries':summaries,'fold_parameters':parameters,
            'fit_pixel_count_per_image':args.pixels,'baseline_exact_reproduction':True,
            'features':'prediction-only quantiles/spread/near/far fraction; no GT mask used in feature extraction; target GT only on fitting folds'}
    finish_run(folder,meta,result);print(json.dumps(summaries,indent=2),flush=True)
if __name__=='__main__':main()
