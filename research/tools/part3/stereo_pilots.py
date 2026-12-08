"""Independent 5-scene mechanism pilots, not a replay of teammate raw runs."""
from common import *
from local_pilots import label
import os
REUSE=Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4]))
sys.path.insert(0,str(REUSE/'src'))
from aiaa3201_depth.part1_stereo import build_matcher
from aiaa3201_depth.common import read_pfm, parse_middlebury_calibration
SCENES=['Adirondack','Jadeplant','Motorcycle','PianoL','Playtable']
EXPLORE=set(SCENES[:2])

def usable(d,c):return np.isfinite(d)&(d>0)&(d+c['doffs']>0)

def consistency(d,dr,left,right,c):
    h,w=d.shape;xx,yy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));mx=xx-d
    sampled=cv2.remap(dr,mx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-1000)
    rv=cv2.remap(usable(dr,c).astype(np.float32),mx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>.999
    good=usable(d,c)&rv&(mx>=0)&(mx<=w-1)
    lr=np.where(good,np.abs(d-sampled),1000).astype(np.float32)
    photo=np.abs(left.astype(np.float32)-cv2.remap(right,mx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT))
    return lr,photo,good

def metric(d,gt,c,reference=None):
    truth=np.isfinite(gt)&(gt>0);v=truth&usable(d,c);den=int(truth.sum())
    def avg(x,mask):return float(np.mean(x[mask])) if mask.any() else None
    e=np.abs(d-gt);z=c['focal_px']*c['baseline']/1000/np.maximum(d+c['doffs'],1e-6)
    gz=c['focal_px']*c['baseline']/1000/np.maximum(gt+c['doffs'],1e-6)
    r={'GT_pixels':den,'predicted_GT_pixels':int(v.sum()),'coverage':float(v.sum()/den),
       'MAE_px':avg(e,v),'RMSE_px':float(np.sqrt(np.mean(e[v]**2))) if v.any() else None,
       'depth_AbsRel':avg(np.abs(z-gz)/np.maximum(gz,1e-6),v)}
    if reference is not None:
        old=truth&usable(reference,c);common=v&old;extra=v&~old
        r.update(common_pixels=int(common.sum()),common_MAE_px=avg(e,common),
            reference_common_MAE_px=avg(np.abs(reference-gt),common),added_pixels=int(extra.sum()),
            added_coverage=float(extra.sum()/den),added_MAE_px=avg(e,extra),
            added_depth_AbsRel=avg(np.abs(z-gz)/np.maximum(gz,1e-6),extra),lost_pixels=int(np.sum(old&~v)))
    return r

def fill_small(d,rgb,trust,c,area_limit,radius,color_sigma):
    valid=usable(d,c);n,components,stats,_=cv2.connectedComponentsWithStats((~valid).astype(np.uint8),8)
    q=d.copy();filled=np.zeros(d.shape,bool);h,w=d.shape;reliable=trust&valid
    for component in range(1,n):
        x,y,cw,ch,area=stats[component]
        if area>area_limit or x==0 or y==0 or x+cw>=w or y+ch>=h:continue
        ys,xs=np.nonzero(components[y:y+ch,x:x+cw]==component)
        for py,px in zip(ys+y,xs+x):
            y0=max(0,py-radius);y1=min(h,py+radius+1);x0=max(0,px-radius);x1=min(w,px+radius+1)
            mask=reliable[y0:y1,x0:x1];dy,dx=np.nonzero(mask)
            if len(dy)<4:continue
            values=d[y0:y1,x0:x1][mask]
            # Do not bridge a large disparity jump; RGB similarity alone can copy texture.
            if np.quantile(values,.9)-np.quantile(values,.1)>3:continue
            colors=rgb[y0:y1,x0:x1][mask].astype(np.float32);distance=np.sum((colors-rgb[py,px].astype(np.float32))**2,axis=1)
            weight=np.exp(-distance/(2*color_sigma**2))/np.maximum((dy+y0-py)**2+(dx+x0-px)**2,1)
            if weight.sum()<.02:continue
            q[py,px]=np.sum(weight*values)/weight.sum();filled[py,px]=True
    return q,filled

def anchored(relative,d,anchors,c):
    mask=anchors.copy();mask[1::2,:]=False;mask[:,1::2]=False
    if mask.sum()<100:return None,{'status':'insufficient_anchors','n':int(mask.sum())}
    x=relative[mask].astype(float);target=(d[mask]+c['doffs'])/(c['focal_px']*c['baseline']/1000)
    X=np.column_stack([x,np.ones(len(x))]);beta=np.linalg.lstsq(X,target,rcond=None)[0]
    for _ in range(4):
        error=X@beta-target;scale=max(float(np.median(np.abs(error))),1e-6);weights=np.minimum(1,1.5*scale/np.maximum(np.abs(error),1e-8))
        beta=np.linalg.lstsq(X*np.sqrt(weights[:,None]),target*np.sqrt(weights),rcond=None)[0]
    if beta[0]<=0:return None,{'status':'nonpositive_scale','n':int(mask.sum()),'beta':beta.tolist()}
    inverse=beta[0]*relative+beta[1]
    disp=inverse*(c['focal_px']*c['baseline']/1000)-c['doffs']
    # Negative disparity is not a usable stereo prediction; retain it as invalid, no score plug.
    return disp.astype(np.float32),{'status':'fit','n':int(mask.sum()),'beta':beta.tolist(),'invalid_fraction':float(np.mean(~usable(disp,c)))}

def main():
    asset=json.loads((OUT/'stereo-assets.json').read_text());assert asset['status']=='ready'
    folder,meta=start_run('stereo-001',['C1','C2','C3','C4'],{
        'scenes':SCENES,'explore_scenes':sorted(EXPLORE),'check_scenes':SCENES[2:],
        'scope':'nonrandom independent mechanism check including known hard scenes; NOT teammate original run',
        'source_commit':'91dfedc461382e40598ae4be7becc4823c4ba318','GT_used_for_rules_or_alignment':False,
        'reliability':'mapped right-to-left disparity consistency, 1px trusted threshold',
        'small_holes':{'area':[16,64,256],'radius':[3,7],'color_sigma':[20,40],'max_neighbor_disparity_spread_px':3},
        'C4':'DAv2 Small, FP32 518; robust affine relative inverse-depth to reliable stereo inverse depth, no GT fit'})
    snapshot=folder/'source_snapshot'
    for name in ['part1_stereo.py','common.py']:
        source=REUSE/'src/aiaa3201_depth'/name;target=snapshot/('teammate_'+name);shutil.copy2(source,target)
    meta['reused_source_sha256']={p.name:sha(p) for p in snapshot.glob('teammate_*.py')};dump(folder/'run.json',meta)
    import torch
    da=json.loads((OUT/'dav2-assets.json').read_text());sys.path.insert(0,str(ROOT/'sources/repositories/depth-anything-v2-pilot'))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384]);model.load_state_dict(torch.load(ROOT/da['checkpoint'],map_location='cpu',weights_only=True),strict=True);model.cuda().eval()
    records=[];risks=[];fits=[];conditions=[];start=time.perf_counter()
    try:
        for scene in SCENES:
            source=ROOT/'sources/datasets/middlebury-pilot';data=source/'data'/scene;gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze()
            c=parse_middlebury_calibration(data/'calib.txt');left=cv2.imread(str(data/'im0.png'));right=cv2.imread(str(data/'im1.png'));assert left is not None and left.shape==right.shape and gt.shape==left.shape[:2]
            lg=cv2.cvtColor(left,cv2.COLOR_BGR2GRAY);rg=cv2.cvtColor(right,cv2.COLOR_BGR2GRAY);role='explore' if scene in EXPLORE else 'check';disps={};lr={};photo={};trusted={};params={}
            for algo in ['bm','sgbm']:
                matcher,params[algo]=build_matcher(algo,c);d=matcher.compute(lg,rg).astype(np.float32)/16
                matcher,_=build_matcher(algo,c);dr=matcher.compute(rg[:,::-1].copy(),lg[:,::-1].copy()).astype(np.float32)[:,::-1].copy()/16
                disps[algo]=d;lr[algo],photo[algo],right_ok=consistency(d,dr,lg,rg,c);trusted[algo]=usable(d,c)&right_ok&(lr[algo]<=1)
                good=np.isfinite(gt)&(gt>0)&usable(d,c);err=np.abs(d[good]-gt[good]);risk={}
                for signal,s in [('LR',lr[algo]),('LR_photo',lr[algo]+photo[algo]*.05)]:
                    order=np.argsort(s[good],kind='stable');curve={}
                    for fraction in [.9,.75,.5]:
                        n=max(1,int(len(err)*fraction));curve[str(fraction)]={'MAE_px':float(np.mean(err[order[:n]])),
                            'same_coverage_random_expected_MAE_px':float(np.mean(err)),'absolute_GT_coverage':float(n/np.sum(np.isfinite(gt)&(gt>0)))}
                    risk[signal]=curve
                risks.append({'scene':scene,'role':role,'algorithm':algo,'curves':risk})
            sg=disps['sgbm'];bm=disps['bm'];variants={'sgbm':sg,'bm':bm,'C1_sgbm_LR1':np.where(trusted['sgbm'],sg,-1).astype(np.float32)}
            for area,radius,sigma in [(16,3,20),(64,7,20),(256,7,40)]:
                tag=f'C2_holes_a{area}_r{radius}_c{sigma}';variants[tag],_=fill_small(sg,left,trusted['sgbm'],c,area,radius,sigma)
            for margin in [.5,2.]:
                choose=trusted['bm']&((~usable(sg,c))|(lr['bm']+margin<lr['sgbm']))
                variants[f'C3_select_m{margin}']=np.where(choose,bm,sg).astype(np.float32)
            with torch.inference_mode():relative=model.infer_image(left,input_size=518)
            assert relative.shape==gt.shape and np.isfinite(relative).all()
            (folder/'arrays').mkdir(exist_ok=True)
            np.savez_compressed(folder/'arrays'/f'{scene}.npz',bm=bm,sgbm=sg,bm_lr=lr['bm'],sgbm_lr=lr['sgbm'],relative=relative)
            gradient=np.hypot(cv2.Sobel(sg,cv2.CV_32F,1,0)/8,cv2.Sobel(sg,cv2.CV_32F,0,1)/8)
            for mode,anchors in [('LR',trusted['sgbm']),('LR_flat',trusted['sgbm']&(gradient<2))]:
                proposed,fit=anchored(relative,sg,anchors,c);fits.append({'scene':scene,'anchor_mode':mode,**fit})
                if proposed is not None:
                    variants[f'C4_holes_{mode}']=np.where(usable(sg,c),sg,proposed)
                    variants[f'C4_unreliable_{mode}']=np.where(trusted['sgbm'],sg,proposed)
            truth=np.isfinite(gt)&(gt>0);both=truth&usable(sg,c)&usable(bm,c)
            conditions.append({'scene':scene,'role':role,'sgbm_coverage':float(np.mean(usable(sg,c)[truth])),
                'BM_better_by_1px_fraction_in_common':float(np.mean((np.abs(bm-gt)+1<np.abs(sg-gt))[both])),
                'BM_extra_GT_pixels':int(np.sum(truth&usable(bm,c)&~usable(sg,c))),
                'sgbm_trusted_GT_coverage':float(np.mean(trusted['sgbm'][truth])),
                'trusted_anchor_pixels':int(trusted['sgbm'].sum()),'calibration':c,'matcher_parameters':params})
            for name,d in variants.items():records.append({'scene':scene,'role':role,'variant':name,**metric(d,gt,c,sg)})
            def color(d):
                z=np.uint8(np.clip(d/max(c['ndisp'],1),0,1)*255);out=cv2.applyColorMap(z,cv2.COLORMAP_INFERNO);out[~usable(d,c)]=(255,0,255);return out
            show=['sgbm','C1_sgbm_LR1','C2_holes_a64_r7_c20','C3_select_m0.5','C4_unreliable_LR']
            tiles=[label(left,scene+' RGB'),label(color(gt),'GT disparity')]+[label(color(variants[n]),n) for n in show if n in variants]
            cv2.imwrite(str(folder/f'{scene}_comparison.jpg'),np.hstack(tiles))
            print(json.dumps({'scene':scene,'seconds':time.perf_counter()-start,'variants':len(variants)}),flush=True)
        summary={}
        for name in sorted({r['variant'] for r in records}):
            summary[name]={}
            for role in ['explore','check']:
                rr=[r for r in records if r['variant']==name and r['role']==role];summary[name][role]={}
                for key in ['coverage','MAE_px','depth_AbsRel','common_MAE_px','reference_common_MAE_px','added_coverage','added_MAE_px','added_depth_AbsRel']:
                    v=[r[key] for r in rr if r[key] is not None];summary[name][role][key]=float(np.mean(v)) if v else None
        selected={prefix:min([n for n in summary if n.startswith(prefix)],key=lambda n:summary[n]['explore']['MAE_px']) for prefix in ['C2_','C3_','C4_']}
        write_csv(folder/'per_scene.csv',records)
        result={'summary':summary,'selected_on_explore_MAE_only':selected,'reliability_curves':risks,'conditions':conditions,'anchor_fits':fits,
            'elapsed_seconds':time.perf_counter()-start,'limits':'5 nonrandom trainQ scenes; selection-aware development screen; report accuracy WITH coverage; no teammate original raw replay or NYU RGB-only claim'}
        finish_run(folder,meta,result);print(json.dumps({'selected':selected,'summary':summary},indent=2),flush=True)
    except Exception:
        import traceback
        meta.update(status='failed',error=traceback.format_exc(),ended_utc=stamp());dump(folder/'run.json',meta);event('run_failed',name=meta['name'],error=meta['error']);raise
if __name__=='__main__':main()
