"""Targeted follow-up: full-color guidance and native-score-guided flip fusion."""
from common import *
from local_pilots import guided, local_metrics, score_risk, label, color_depth
def color_guided(rgb,p,r,eps):
    image=rgb.astype(np.float32)/255;k=(2*r+1,2*r+1)
    box=lambda a:cv2.boxFilter(a,-1,k,borderType=cv2.BORDER_REFLECT)
    mi=box(image);mp=box(p);cov=box(image*p[:,:,None])-mi*mp[:,:,None]
    matrix=np.empty((*p.shape,3,3),np.float32)
    for j in range(3):
        for l in range(3):matrix[:,:,j,l]=box(image[:,:,j]*image[:,:,l])-mi[:,:,j]*mi[:,:,l]+(eps if j==l else 0)
    a=np.linalg.solve(matrix,cov[:,:,:,None]).squeeze(-1);b=mp-np.sum(a*mi,axis=2)
    return np.maximum(np.sum(box(a)*image,axis=2)+box(b),.001).astype(np.float32)
def ranks(a):
    order=np.argsort(a.ravel(),kind='stable');rank=np.empty(a.size,np.float32);rank[order]=np.arange(a.size,dtype=np.float32)/max(a.size-1,1);return rank.reshape(a.shape)
def main():
    m=manifest();explore=set(m['explore_ids']);check=set(m['extension_ids']);ids=sorted(explore|check)
    folder,meta=start_run('local-002',['A3','A4','A5','B2'],{'followup_reason':'first local gains tiny and flip holdout mixed; full-color guidance, score-weighted flip, fresh extension scenes','explore_ids':sorted(explore),'check_ids':sorted(check),'gpu':'gpu-002','score_comparison':'within-input percentile ranks; heuristic, not cross-input probability calibration'})
    rec={};risks=[]
    for idx,rgb,g,p in rows(ids):
        arrays=np.load(OUT/'gpu-002/arrays'/f'{idx:04d}.npz');fl=arrays['flip'];ro=ranks(arrays['confidence']);rf=ranks(arrays['flip_confidence'])
        variants={'baseline':p,'A4_self_fixed':guided(p/10,p,3,.001),'A5_gray_fixed':guided(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255,p,3,.001),'B2_harmonic_fixed':2/(1/p+1/fl)}
        for r in [3,7]:
            for eps in [.001,.01]:variants[f'A5_color_r{r}_e{eps}']=color_guided(rgb,p,r,eps)
        for temperature in [.25,.5,1.]:
            wo=np.exp(-ro/temperature);wf=np.exp(-rf/temperature);variants[f'A3_rank_flip_t{temperature}']=(wo+wf)/(wo/p+wf/fl)
        select=(ro>.75)&(rf<.5)
        mask=cv2.GaussianBlur(select.astype(np.float32),(5,5),1)
        variants['A3_selective_flip']=1/((1-mask)/p+mask/fl)
        for name,q in variants.items():rec.setdefault(name,[]).append({'id':idx,'role':'explore' if idx in explore else 'check',**local_metrics(q,g)})
        risks.append({'id':idx,'role':'explore' if idx in explore else 'check','curve':score_risk(p,g,arrays['confidence'])})
    summary={}
    for name,rr in rec.items():
        summary[name]={}
        for role in ['explore','check']:
            selected=[x for x in rr if x['role']==role];s=aggregate(selected)
            for key in ['edge_AbsRel','interior_AbsRel']:s[key]=float(np.mean([x[key] for x in selected if x[key] is not None]))
            summary[name][role]=s
        write_csv(folder/f'{name}.csv',rr)
    chosen={prefix:min([n for n in rec if n.startswith(prefix+'_')],key=lambda n:summary[n]['explore']['AbsRel']) for prefix in ['A3','A5']}
    risk75={role:{k:float(np.mean([x['curve']['0.75'][k] for x in risks if x['role']==role])) for k in risks[0]['curve']['0.75']} for role in ['explore','check']}
    finish_run(folder,meta,{'summary':summary,'selected_on_explore_only':chosen,'risk75':risk75,'risk_curves_auxiliary_only':True})
    print(json.dumps({'chosen':chosen,'baseline':summary['baseline'],'selected':{k:summary[v] for k,v in chosen.items()},'self':summary['A4_self_fixed'],'flip':summary['B2_harmonic_fixed'],'risk75':risk75},indent=2),flush=True)
if __name__=='__main__':main()
