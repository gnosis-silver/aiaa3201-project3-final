"""Local pilots with exploration-only configuration selection and fixed check groups."""
from __future__ import annotations
import argparse
from common import *
def guided(i,p,r,eps):
    i=i.astype(np.float32);p=p.astype(np.float32);k=(2*r+1,2*r+1)
    box=lambda a:cv2.boxFilter(a,-1,k,borderType=cv2.BORDER_REFLECT)
    mi=box(i);mp=box(p);cov=box(i*p)-mi*mp;var=np.maximum(box(i*i)-mi*mi,0)
    a=cov/(var+eps);b=mp-a*mi
    return np.maximum(box(a)*i+box(b),.001).astype(np.float32)
def variants(rgb,p):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    result={'baseline':p}
    for sig in [.05,.15,.35]:result[f'A4_bilateral_{sig}']=cv2.bilateralFilter(p,9,sig,4)
    for r in [3,7]:
        for eps in [.0001,.001]:result[f'A4_self_r{r}_e{eps}']=guided(p/10,p,r,eps)
        for eps in [.001,.01]:
            q=guided(gray,p,r,eps)
            result[f'A5_gray_r{r}_e{eps}']=q
            result[f'A5_gray_r{r}_e{eps}_half']=(q+p)/2
    return result
def local_metrics(q,g):
    r=diagnostics(q,g);t=crop(g);v=valid_gt(t)
    gx=cv2.Sobel(t,cv2.CV_32F,1,0,ksize=3)/8;gy=cv2.Sobel(t,cv2.CV_32F,0,1,ksize=3)/8
    edge=cv2.dilate((np.hypot(gx,gy)>.1).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&v
    err=np.abs(np.clip(crop(q),.001,10)-t)/np.maximum(t,.001)
    for key,mask in [('edge',edge),('interior',v&~edge)]:r[key+'_AbsRel']=float(np.mean(err[mask])) if mask.any() else None
    return r
def score_risk(p,g,score):
    t=crop(g);v=valid_gt(t);a=np.clip(crop(p)[v],.001,10);b=t[v]
    error=np.abs(a-b)/b;log=np.log(a/b);shape_error=np.abs(log-np.median(log));s=crop(score)[v]
    order=np.argsort(s,kind='stable');oracle=np.argsort(error);oracle_shape=np.argsort(shape_error)
    result={}
    for frac in [1.,.9,.75,.5]:
        n=max(1,int(len(error)*frac));label=str(frac)
        result[label]={'retained_AbsRel':float(np.mean(error[order[:n]])),'expected_random_AbsRel':float(error.mean()),'oracle_AbsRel':float(np.mean(error[oracle[:n]])),
            'retained_SI_log_error':float(np.mean(shape_error[order[:n]])),'expected_random_SI_log_error':float(shape_error.mean()),'oracle_SI_log_error':float(np.mean(shape_error[oracle_shape[:n]]))}
    return result
def color_depth(p):return cv2.applyColorMap(np.uint8(np.clip(p/10,0,1)*255),cv2.COLORMAP_INFERNO)
def label(image,text):
    small=cv2.resize(image,(320,240));canvas=np.zeros((268,320,3),np.uint8);canvas[28:]=small
    cv2.putText(canvas,text,(4,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA);return canvas
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='local-001');ap.add_argument('--gpu',default='gpu-001');ap.add_argument('--extension',action='store_true');args=ap.parse_args()
    m=manifest();explore=set(m['explore_ids']);check=set(m['extension_ids'] if args.extension else m['check_ids']);ids=sorted(explore|check)
    gpu=OUT/args.gpu/'arrays'
    folder,meta=start_run(args.name,['A3','A4','A5','B2'],{'ids':ids,'explore_ids':sorted(explore),'check_ids':sorted(check),'gpu_arrays':args.gpu,'guidance':'grayscale RGB luminance, not full-color guidance','native_score_high_is_worse':True})
    all_records={};risks=[]
    # Configuration selection uses exploration groups only. Holdout is not consulted.
    for idx,rgb,g,p in rows(ids):
        vv=variants(rgb,p)
        extra=np.load(gpu/f'{idx:04d}.npz');fl=extra['flip']
        vv['B2_arithmetic']=(p+fl)/2;vv['B2_geometric']=np.sqrt(p*fl);vv['B2_harmonic']=2/(1/p+1/fl)
        for name,q in vv.items():all_records.setdefault(name,[]).append({'id':idx,'role':'explore' if idx in explore else 'check',**local_metrics(q,g)})
        for signal,score in [('native',extra['confidence']),('flip_disagreement',np.abs(np.log(np.maximum(fl,.001)/np.maximum(p,.001))))]:
            risks.append({'id':idx,'role':'explore' if idx in explore else 'check','signal':signal,'curve':score_risk(p,g,score)})
    def average(records,role):
        selected=[x for x in records if x['role']==role];r=aggregate(selected)
        for key in ['edge_AbsRel','interior_AbsRel']:r[key]=float(np.mean([x[key] for x in selected if x[key] is not None]))
        return r
    summary={name:{role:average(rr,role) for role in ['explore','check']} for name,rr in all_records.items()}
    chosen={prefix:min([name for name in summary if name.startswith(prefix+'_')],key=lambda n:summary[n]['explore']['AbsRel']) for prefix in ['A4','A5','B2']}
    filter_name=min([chosen['A4'],chosen['A5']],key=lambda n:summary[n]['explore']['AbsRel'])
    gates={};illustrations=[];example_ids=set(sorted(check)[:3]+sorted(explore)[:3])
    for idx,rgb,g,p in rows(ids):
        extra=np.load(gpu/f'{idx:04d}.npz');q=variants(rgb,p)[filter_name]
        for fraction in [.25,.5]:
            score=extra['confidence'];threshold=np.quantile(crop(score),1-fraction)
            mask=cv2.GaussianBlur((score>=threshold).astype(np.float32),(5,5),1)
            z=p+(q-p)*mask;name=f'A3_gated_{fraction}'
            gates.setdefault(name,[]).append({'id':idx,'role':'explore' if idx in explore else 'check',**local_metrics(z,g)})
        if idx in example_ids:
            err=np.abs(p-g)/np.maximum(g,.001)
            er=cv2.applyColorMap(np.uint8(np.clip(err,0,1)*255),cv2.COLORMAP_MAGMA)
            sheet=np.hstack([label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID {idx} RGB'),label(color_depth(g),'GT 0-10m'),label(color_depth(p),'baseline 0-10m'),label(color_depth(q),filter_name[:35]),label(er,'baseline AbsRel 0-1')])
            cv2.imwrite(str(folder/f'example_{idx:04d}.jpg'),sheet);illustrations.append(idx)
    for name,rr in gates.items():all_records[name]=rr;summary[name]={role:average(rr,role) for role in ['explore','check']}
    chosen['A3']=min(gates,key=lambda n:summary[n]['explore']['AbsRel'])
    risk_summary={}
    for signal in ['native','flip_disagreement']:
        risk_summary[signal]={}
        for role in ['explore','check']:
            rr=[x for x in risks if x['signal']==signal and x['role']==role]
            risk_summary[signal][role]={frac:{k:float(np.mean([x['curve'][frac][k] for x in rr])) for k in rr[0]['curve'][frac]} for frac in ['1.0','0.9','0.75','0.5']}
    for name,rr in all_records.items():write_csv(folder/f'{name}.csv',rr)
    result={'scope':'EXPLORATORY PILOT ONLY; no test or significance claim','summary':summary,'selected_on_explore_only':chosen,'gated_filter':filter_name,'risk_summary':risk_summary,
            'risk_curves_are_auxiliary_not_official_mask':True,'example_ids':illustrations,'shape_error_uses_per_image_GT_median_only_for_diagnostic_not_inference':True}
    dump(folder/'risk_per_image.json',risks);finish_run(folder,meta,result)
    print(json.dumps({'selected':chosen,'baseline':summary['baseline'],'chosen_results':{k:summary[v] for k,v in chosen.items()},'risk75':{s:{r:risk_summary[s][r]['0.75'] for r in ['explore','check']} for s in risk_summary}},indent=2),flush=True)
if __name__=='__main__':main()
