"""Borrow edge placement from DAv2; all metric endpoint values come from UniDepth."""
from core import *
import cv2
import argparse
from scipy.ndimage import distance_transform_edt

def gradients(a):
    a=np.asarray(a,dtype=np.float32)
    return cv2.Sobel(a,cv2.CV_32F,1,0)/8,cv2.Sobel(a,cv2.CV_32F,0,1)/8

def structure_candidates(rgb,p,relative,confidence=None,radii=(2,4,8),sharpness=4.,limit=.15,endpoint_sigma=0.,gates=('geometry','rgb','both','uncertain'),strengths=(.25,.5,1.),bilateral=True):
    lo,hi=np.quantile(relative,[.05,.95]);r=((relative-lo)/max(hi-lo,1e-6)).astype(np.float32)
    rx,ry=gradients(r);norm=np.hypot(rx,ry);nx=rx/np.maximum(norm,1e-6);ny=ry/np.maximum(norm,1e-6)
    yy,xx=np.indices(p.shape,dtype=np.float32);lp=np.log(np.maximum(p,.001))
    px,py=gradients(lp);pn=np.hypot(px,py);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    gx,gy=gradients(gray);gn=np.hypot(gx,gy)
    rmask=norm>=max(float(np.quantile(crop(norm),.90)),.008)
    band=cv2.dilate(rmask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    photo=cv2.dilate((gn>max(float(np.quantile(crop(gn),.65)),.015)).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    pband=cv2.dilate((pn>max(float(np.quantile(crop(pn),.85)),.008)).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    uncertain=confidence>=np.quantile(crop(confidence),.5) if confidence is not None else np.ones(p.shape,bool)
    output={};raw_deltas={}
    endpoint_lp=cv2.GaussianBlur(lp,(0,0),endpoint_sigma) if endpoint_sigma else lp
    for radius in radii:
        remap=lambda z,sgn:cv2.remap(z,xx+sgn*radius*nx,yy+sgn*radius*ny,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
        rl,rh=remap(r,-1),remap(r,1);pl,ph=remap(endpoint_lp,-1),remap(endpoint_lp,1)
        span=rh-rl;weight=np.clip((r-rl)/np.maximum(span,1e-5),0,1)
        soft=(np.tanh(sharpness*(weight-.5))+np.tanh(sharpness/2))/(2*np.tanh(sharpness/2))
        desired=pl+(ph-pl)*soft
        support=band&(span>.03)&(np.abs(ph-pl)>.03)&((ph-pl)*span<0)&(np.abs(ph-pl)<1.0)
        delta=np.clip(desired-lp,-limit,limit)
        raw_deltas[radius]=np.where(support,delta,0)
        for gate,extra in [('geometry',np.ones(p.shape,bool)),('rgb',photo),('both',photo&pband),('uncertain',uncertain&photo)]:
            if gate not in gates:continue
            for strength in strengths:
                tag=f'snap_r{radius}_{gate}_s{strength}'
                use=support&extra
                output[tag]=np.where(use,np.exp(lp+strength*delta),p).astype(np.float32)
    # Structure-guided averaging control, using only UniDepth meter values.
    if bilateral:
        den=np.zeros_like(p);num=np.zeros_like(p)
        for dy in [-4,0,4]:
            for dx in [-4,0,4]:
                neighbor_r=cv2.remap(r,xx+dx,yy+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
                neighbor_p=cv2.remap(p,xx+dx,yy+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
                w=np.exp(-((neighbor_r-r)/.05)**2-(dx*dx+dy*dy)/32)
                num+=w*neighbor_p;den+=w
        proposal=num/np.maximum(den,1e-5)
        output['structure_bilateral']=np.maximum(np.where(band,.5*p+.5*proposal,p),.001).astype(np.float32)
    return output,dict(DAv2_normalized=r,DAv2_edges=norm,UniDepth_edges=pn,raw_deltas=raw_deltas)

def edge_diagnostics(p,g,rel):
    truth=crop(g);valid=valid_gt(truth)
    tx,ty=gradients(np.log(np.maximum(truth,.001)));tg=np.hypot(tx,ty)
    te=(tg>.04)&valid
    dgt=distance_transform_edt(~te)
    rows={}
    for name,a in [('unidepth',np.log(np.maximum(crop(p),.001))),('dav2',crop(rel))]:
        ax,ay=gradients(a.astype(np.float32));grad=np.hypot(ax,ay)
        # Equal edge count controls for arbitrary relative-depth scale/contrast.
        frac=float(np.clip(te.sum()/max(valid.sum(),1),.005,.2));cut=np.quantile(grad[valid],1-frac)
        edge=(grad>=cut)&valid;de=distance_transform_edt(~edge)
        rows[name]=dict(edge_fraction=float(edge.sum()/valid.sum()),precision2=float(np.mean(dgt[edge]<=2)),
                        recall2=float(np.mean(de[te]<=2)) if te.any() else None,
                        mean_GT_edge_distance=float(np.mean(de[te])) if te.any() else None)
    return rows

def local_metric(q,g):
    out=metrics(q,g);t=crop(g);v=valid_gt(t);gx,gy=gradients(t)
    edge=cv2.dilate((np.hypot(gx,gy)>.1).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&v
    err=np.abs(np.clip(crop(q),.001,10)-t)/np.maximum(t,.001)
    out.update(edge_AbsRel=float(np.mean(err[edge])) if edge.any() else None,
               interior_AbsRel=float(np.mean(err[v&~edge])) if (v&~edge).any() else None)
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='structure-001');args=ap.parse_args()
    m=manifest();ids=m['local160_ids'];pm=previous.manifest();explore=set(pm['explore_ids']);rows=[];edges=[];changes=[]
    folder,meta=start(args.name,'structure',dict(ids=ids,selection='explore64 only; other96 development audit',
        mechanism='DAv2 edge-guided endpoint snapping; metric endpoints from UniDepth only; no GT alignment',
        radii=[2,4,8],strengths=[.25,.5,1.],original_predictions_unchanged=True))
    try:
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            rel=np.load(previous.PILOTS/'dav2-001/arrays'/f'{idx:04d}.npy')
            with np.load(previous.PILOTS/'gpu-002/arrays'/f'{idx:04d}.npz') as a:conf=a['confidence']
            variants,info=structure_candidates(rgb,p,rel,conf);role='explore' if idx in explore else 'other'
            rows.append(dict(id=idx,role=role,variant='baseline',**local_metric(p,g)))
            for name,q in variants.items():
                rows.append(dict(id=idx,role=role,variant=name,**local_metric(q,g)))
                changes.append(dict(id=idx,variant=name,changed_fraction=float(np.mean(np.abs(q-p)>1e-5)),mean_depth_change=float(np.mean(np.abs(q-p)))))
            ed=edge_diagnostics(p,g,rel);edges.extend(dict(id=idx,role=role,model=k,**v) for k,v in ed.items())
            if n%10==0:print(json.dumps(dict(done=n+1,total=len(ids))),flush=True)
        csvout(folder/'per_image.csv',rows);csvout(folder/'edge_localization.csv',edges);csvout(folder/'changes.csv',changes)
        summary={}
        for name in sorted({r['variant'] for r in rows}):
            summary[name]={}
            for role in ['explore','other','all']:
                rr=[r for r in rows if r['variant']==name and (role=='all' or r['role']==role)]
                s=aggregate(rr);s.update({k:float(np.mean([r[k] for r in rr if r[k] is not None])) for k in ['edge_AbsRel','interior_AbsRel']})
                summary[name][role]=s
        selected=min([v for v in summary if v!='baseline'],key=lambda v:summary[v]['explore']['AbsRel'])
        edge_summary={k:{role:{f:float(np.mean([r[f] for r in edges if r['model']==k and (role=='all' or r['role']==role)])) for f in ['precision2','recall2','mean_GT_edge_distance']} for role in ['explore','other','all']} for k in ['unidepth','dav2']}
        dump(folder/'selection.json',dict(selected=selected,basis='explore64 minimum AbsRel; no claim best after audit'))
        finish(folder,meta,dict(summary=summary,selected=selected,edge_localization=edge_summary,no_test_access=True,
            limits='All reused development. GT edge localization is a diagnostic; RGB texture need not be geometric edge. Endpoint values retained from UniDepth; relative model may still shift a boundary wrongly.'))
        print(json.dumps(dict(selected=selected,baseline=summary['baseline'],chosen=summary[selected],edges=edge_summary),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
