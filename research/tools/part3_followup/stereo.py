"""Conditional local planes with monocular fallback, plus anchor support audit."""
from core import *
from stereo_pilots import usable,metric,anchored,SCENES,read_pfm,parse_middlebury_calibration
from stereo_followup import nearest_fill,row_fill
from scipy.ndimage import distance_transform_edt
CONFIGS=[dict(name='strict',area=64,radius=7,residual=.35),dict(name='balanced',area=256,radius=9,residual=.5),
         dict(name='larger',area=1024,radius=15,residual=.75)]
def robust_fit(X,y):
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(3):
        e=X@beta-y;s=max(float(np.median(np.abs(e))),.1);w=np.minimum(1,1.5*s/np.maximum(np.abs(e),1e-6))
        beta=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
    return beta
def route(d,mono,trust,c,config,gt):
    valid=usable(d,c);q=np.where(valid,d,mono);n,lab,stats,_=cv2.connectedComponentsWithStats((~valid).astype(np.uint8),8)
    proposals=[];changed=np.zeros(d.shape,bool);h,w=d.shape;r=config['radius']
    for k in range(1,n):
        x,y,cw,ch,area=[int(v) for v in stats[k]]
        if area>config['area'] or x==0 or y==0 or x+cw>=w or y+ch>=h:continue
        x0=max(0,x-r);x1=min(w,x+cw+r);y0=max(0,y-r);y1=min(h,y+ch+r)
        hole=lab[y0:y1,x0:x1]==k
        ring=cv2.dilate(hole.astype(np.uint8),np.ones((2*r+1,2*r+1),np.uint8)).astype(bool)&~hole
        support=ring&trust[y0:y1,x0:x1];ys,xs=np.nonzero(support)
        if len(xs)<16:continue
        xx=(xs+x0-(x+cw/2))/max(cw,r);yy=(ys+y0-(y+ch/2))/max(ch,r)
        X=np.column_stack([xx,yy,np.ones(len(xs))]);values=d[y0:y1,x0:x1][support]
        check=((xs+x0)//3+(ys+y0)//3)%3==0;fit=~check
        if fit.sum()<12 or check.sum()<4 or np.linalg.cond(X[fit])>1000:continue
        if np.quantile(values,.9)-np.quantile(values,.1)>3:continue
        beta=robust_fit(X[fit],values[fit]);check_error=float(np.mean(np.abs(X[check]@beta-values[check])))
        if check_error>config['residual']:continue
        if config.get('relative_check'):
            mono_check=mono[y0:y1,x0:x1][support][check]
            mono_error=float(np.mean(np.abs(mono_check-values[check])))
            if check_error+.1>=.8*mono_error:continue
        beta=robust_fit(X,values);hy,hx=np.nonzero(hole)
        H=np.column_stack([(hx+x0-(x+cw/2))/max(cw,r),(hy+y0-(y+ch/2))/max(ch,r),np.ones(len(hx))])
        pred=(H@beta).astype(np.float32)
        lo,hi=np.quantile(values,[.05,.95])
        accept=np.isfinite(pred)&(pred>0)&(pred+c['doffs']>0)&(pred>=lo-1)&(pred<=hi+1)
        ay=hy[accept]+y0;ax=hx[accept]+x0;pv=pred[accept];q[ay,ax]=pv;changed[ay,ax]=True
        truth=np.isfinite(gt[ay,ax])&(gt[ay,ax]>0)
        proposals.append(dict(component=k,area=area,anchors=len(xs),anchor_check_error=check_error,accepted_pixels=len(ay),
            GT_evaluation_pixels=int(truth.sum()),local_MAE=float(np.mean(np.abs(pv[truth]-gt[ay[truth],ax[truth]]))) if truth.any() else None,
            mono_MAE=float(np.mean(np.abs(mono[ay[truth],ax[truth]]-gt[ay[truth],ax[truth]]))) if truth.any() else None))
    assert np.array_equal(q[valid],d[valid])
    return q,changed,proposals
def main():
    configs=[dict(c,relative_check=True) for c in CONFIGS] if '--benefit' in sys.argv else CONFIGS
    source=ROOT/'sources/datasets/middlebury-pilot'
    scenes=sorted(p.stem for p in (OLD/'stereo-002/arrays').glob('*.npz'))
    folder,meta=start('stereo-003' if '--benefit' in sys.argv else 'stereo-002','hole_routing',dict(scenes=scenes,configurations=configs,
        selection_scenes=SCENES,checks='additional10 previously observed development scenes',GT_not_used_for_route=True,
        original_valid_pixels_preserved=True))
    try:
        records=[];holes=[];strata=[];support=[]
        for scene in scenes:
            a=np.load(OLD/'stereo-002/arrays'/f'{scene}.npz');d=a['sgbm'];relative=a['relative'];mono=a['proposed'];trusted=a['trusted'].astype(bool)
            data=source/'data'/scene;c=parse_middlebury_calibration(data/'calib.txt');gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze()
            valid=usable(d,c);base=np.where(valid,d,mono);truth=np.isfinite(gt)&(gt>0)
            left=cv2.imread(str(data/'im0.png'));role='previous5' if scene in SCENES else 'additional10'
            vv=dict(sgbm=d,mono_complete=base,nearest_complete=np.where(valid,d,nearest_fill(d,valid)),row_complete=row_fill(d,valid))
            changed_masks={}
            for conf in configs:
                q,ch,rr=route(d,mono,trusted,c,conf,gt);name='plane_'+conf['name'];vv[name]=q;changed_masks[name]=ch
                holes.extend([dict(scene=scene,role=role,variant=name,**r) for r in rr])
            grad=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8)
            anchors=trusted&(grad<2);dist=distance_transform_edt(~anchors)/np.hypot(*d.shape)
            added=truth&~valid&usable(mono,c);err=np.abs(mono-gt)
            quant=np.quantile(relative[anchors],[.01,.99]);extra=(relative<quant[0])|(relative>quant[1])
            for lo,hi in zip([0,.01,.03,.08],[.01,.03,.08,np.inf]):
                select=added&(dist>=lo)&(dist<hi)
                strata.append(dict(scene=scene,role=role,type='anchor_distance',bin=f'{lo}-{hi}',pixels=int(select.sum()),
                    MAE=float(np.mean(err[select])) if select.any() else None))
            for stratum_label,select in [('inside_anchor_range',added&~extra),('outside_anchor_range',added&extra)]:
                strata.append(dict(scene=scene,role=role,type='relative_extrapolation',bin=stratum_label,pixels=int(select.sum()),
                    MAE=float(np.mean(err[select])) if select.any() else None))
            yy,xx=np.indices(d.shape);hold=(((yy//16)+(xx//16))%4)==0
            proposed,fit=anchored(relative,d,anchors&~hold,c)
            test=anchors&hold
            support.append(dict(scene=scene,anchors=int(anchors.sum()),GT_added_pixels=int(added.sum()),
                missing_distance_median=float(np.median(dist[added])),extrapolated_missing_fraction=float(np.mean(extra[added])),
                spatial_block_anchor_check_MAE=float(np.mean(np.abs(proposed[test]-d[test]))) if proposed is not None and test.any() else None))
            for name,q in vv.items():
                rr=dict(scene=scene,role=role,variant=name,**metric(q,gt,c,d))
                if name in changed_masks:
                    ch=changed_masks[name]&truth;rr.update(routed_GT_pixels=int(ch.sum()),routed_fraction_of_missing=float(ch.sum()/max(added.sum(),1)),
                        routed_MAE=float(np.mean(np.abs(q[ch]-gt[ch]))) if ch.any() else None,
                        original_mono_routed_MAE=float(np.mean(np.abs(base[ch]-gt[ch]))) if ch.any() else None)
                records.append(rr)
            np.savez_compressed(folder/(scene+'.npz'),**{k:v for k,v in vv.items() if k.startswith('plane_')})
            tiles=[label(left,scene+' RGB'),label(color_depth(np.clip(gt/c['ndisp']*10,0,10)),'GT disparity')]+[label(color_depth(np.clip(vv[k]/c['ndisp']*10,0,10)),k) for k in ['mono_complete','plane_balanced','plane_larger']]
            cv2.imwrite(str(folder/(scene+'_comparison.jpg')),np.hstack(tiles))
            print(json.dumps(dict(scene=scene,holes=len([r for r in holes if r['scene']==scene]))),flush=True)
        summary={}
        for name in sorted(set(r['variant'] for r in records)):
            summary[name]={}
            for role in ['all15','previous5','additional10']:
                rr=[r for r in records if r['variant']==name and (role=='all15' or r['role']==role)]
                sm=dict(scene_count=len(rr))
                for k in ['coverage','MAE_px','common_MAE_px','reference_common_MAE_px','added_MAE_px','routed_fraction_of_missing','routed_MAE','original_mono_routed_MAE']:
                    values=[r[k] for r in rr if r.get(k) is not None];sm[k]=float(np.mean(values)) if values else None
                summary[name][role]=sm
        selected=min(['plane_'+c['name'] for c in CONFIGS],key=lambda k:summary[k]['previous5']['MAE_px'])
        csvout(folder/'per_scene.csv',records);csvout(folder/'per_hole.csv',holes);csvout(folder/'anchor_strata.csv',strata);csvout(folder/'anchor_support.csv',support)
        finish(folder,meta,dict(summary=summary,selected_on_previous5=selected,original_valid_preserved=True,
            anchor_support=support,anchor_strata=strata,limits='all15 training/development, not untouched test; spatial anchor residual is not GT accuracy'))
        print(json.dumps(dict(selected=selected,summary=summary),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
