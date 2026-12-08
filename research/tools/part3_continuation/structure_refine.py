"""Endpoint mechanism refinement plus same-mechanism self-guide control."""
from core import *
import cv2
import argparse
from structure_continue import structure_candidates,local_metric

SPECS={}
for guide in ['dav2','self']:
    for radius in [3,4,6]:
        for sharpness in [2.,4.,8.]:
            for sigma in [0.,1.]:
                name=f'{guide}_r{radius}_k{sharpness}_e{sigma}'
                SPECS[name]=dict(guide=guide,radius=radius,sharpness=sharpness,endpoint_sigma=sigma,limit=.15,strength=.5,gate='rgb')
for limit in [.05,.1,.25]:
    for strength in [.25,.75]:
        SPECS[f'dav2_l{limit}_s{strength}']=dict(guide='dav2',radius=4,sharpness=4.,endpoint_sigma=0.,limit=limit,strength=strength,gate='rgb')

def inference(rgb,p,relative,spec):
    guide=relative if spec['guide']=='dav2' else -np.log(np.maximum(p,.001))
    vv,_=structure_candidates(rgb,p,guide,None,radii=[spec['radius']],sharpness=spec['sharpness'],
        limit=spec['limit'],endpoint_sigma=spec['endpoint_sigma'],gates=[spec['gate']],strengths=[spec['strength']],bilateral=False)
    return next(iter(vv.values()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='structure-003');args=ap.parse_args()
    pm=previous.manifest();m=manifest();explore=set(pm['explore_ids']);ids=m['local160_ids'];rows=[]
    folder,meta=start(args.name,'structure',dict(ids=ids,specs=SPECS,selection='explore64 only; audit96',
        new_control='same endpoint snapping with UniDepth self geometry; avoids attributing simple sharpening to cross-model complementarity'))
    try:
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            rel=np.load(previous.PILOTS/'dav2-001/arrays'/f'{idx:04d}.npy');role='explore' if idx in explore else 'other'
            rows.append(dict(id=idx,role=role,variant='baseline',**local_metric(p,g)))
            for name,spec in SPECS.items():
                q=inference(rgb,p,rel,spec);rows.append(dict(id=idx,role=role,variant=name,**local_metric(q,g)))
            if n%10==0:print(json.dumps(dict(done=n+1,total=len(ids))),flush=True)
        csvout(folder/'per_image.csv',rows);summary={}
        for name in ['baseline',*SPECS]:
            summary[name]={}
            for role in ['explore','other','all']:
                rr=[r for r in rows if r['variant']==name and (role=='all' or role==r['role'])];s=aggregate(rr)
                s.update({k:float(np.mean([r[k] for r in rr if r[k] is not None])) for k in ['edge_AbsRel','interior_AbsRel']});summary[name][role]=s
        selected={guide:min([n for n,c in SPECS.items() if c['guide']==guide],key=lambda n:summary[n]['explore']['AbsRel']) for guide in ['dav2','self']}
        dump(folder/'selection.json',dict(selected=selected,configs={k:SPECS[v] for k,v in selected.items()},selection='explore64 only'))
        finish(folder,meta,dict(summary=summary,selected=selected))
        print(json.dumps(dict(selected=selected,summary={n:summary[n] for n in ['baseline',*selected.values()]}),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
