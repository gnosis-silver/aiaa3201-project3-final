"""Fixed-rule 15-scene expansion with elementary equal-coverage completion controls."""
from stereo_pilots import *
from scipy.ndimage import distance_transform_edt
import zipfile

def expected_risk(errors,scores,fraction):
    n=max(1,int(len(errors)*fraction));threshold=np.partition(scores,n-1)[n-1]
    lower=scores<threshold;equal=scores==threshold;remaining=n-int(lower.sum())
    return float((errors[lower].sum(dtype=np.float64)+remaining*errors[equal].mean(dtype=np.float64))/n)

def nearest_fill(d,mask):
    assert mask.any()
    _,indices=distance_transform_edt(~mask,return_indices=True)
    return d[tuple(indices)].astype(np.float32)

def row_fill(d,mask):
    # Elementary scanline background control: smaller disparity of nearest valid left/right.
    h,w=d.shape;index=np.broadcast_to(np.arange(w),(h,w));li=np.maximum.accumulate(np.where(mask,index,-1),axis=1)
    ri=np.minimum.accumulate(np.where(mask,index,w)[:,::-1],axis=1)[:,::-1]
    lv=np.take_along_axis(d,np.clip(li,0,w-1),axis=1);rv=np.take_along_axis(d,np.clip(ri,0,w-1),axis=1)
    q=np.minimum(np.where(li>=0,lv,np.inf),np.where(ri<w,rv,np.inf));near=nearest_fill(d,mask)
    return np.where(mask,d,np.where(np.isfinite(q),q,near)).astype(np.float32)

def main():
    source=ROOT/'sources/datasets/middlebury-pilot';files=[]
    with zipfile.ZipFile(source/'MiddEval3-data-Q.zip') as z:
        scenes=sorted({Path(x.filename).parts[2] for x in z.infolist() if len(Path(x.filename).parts)==4 and Path(x.filename).parts[1]=='trainingQ' and Path(x.filename).name=='calib.txt'})
    assert len(scenes)==15
    folder,meta=start_run('stereo-002',['C1','C4'],{
        'reason':'C4 mechanisms promising but need elementary filling controls and added scenes; LR ties need unbiased treatment',
        'scenes':scenes,'previous_scenes':SCENES,'new_scenes':[s for s in scenes if s not in SCENES],
        'C4_fixed_anchor':'LR_flat from five-scene exploration; holes-only and unreliable replacement both retained; no retuning',
        'controls':['original','nearest valid fill','scanline min-disparity fill','nearest trusted replacement'],
        'C1':'LR and LR+.05*photo; exact expected error for random boundary ties, no scanline preference',
        'GT_used_for_rules_or_alignment':False,'scope':'15 training scenes, all development; extra 10 not final/untouched test'})
    for kind,archive in [('data','MiddEval3-data-Q.zip'),('gt','MiddEval3-GT0-Q.zip')]:
        with zipfile.ZipFile(source/archive) as z:
            for item in z.infolist():
                parts=Path(item.filename).parts
                if len(parts)!=4 or parts[:2]!=('MiddEval3','trainingQ') or parts[2] not in scenes or parts[-1] not in ['im0.png','im1.png','calib.txt','disp0GT.pfm','mask0nocc.png']:continue
                target=source/kind/parts[2]/parts[-1];target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.write_bytes(z.read(item))
                files.append({'path':str(target.relative_to(ROOT)),'sha256':sha(target)})
    dump(folder/'inputs.json',files)
    import torch
    asset=json.loads((OUT/'dav2-assets.json').read_text());sys.path.insert(0,str(ROOT/'sources/repositories/depth-anything-v2-pilot'))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384]);model.load_state_dict(torch.load(ROOT/asset['checkpoint'],map_location='cpu',weights_only=True),strict=True);model.cuda().eval()
    records=[];risks=[];fits=[];(folder/'arrays').mkdir();start=time.perf_counter()
    try:
        for scene in scenes:
            data=source/'data'/scene;c=parse_middlebury_calibration(data/'calib.txt');gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze();left=cv2.imread(str(data/'im0.png'));right=cv2.imread(str(data/'im1.png'));lg=cv2.cvtColor(left,cv2.COLOR_BGR2GRAY);rg=cv2.cvtColor(right,cv2.COLOR_BGR2GRAY)
            cache=OUT/'stereo-001/arrays'/f'{scene}.npz'
            if cache.exists():
                with np.load(cache,allow_pickle=False) as a:d=a['sgbm'].copy();relative=a['relative'].copy()
            else:
                matcher,_=build_matcher('sgbm',c);d=matcher.compute(lg,rg).astype(np.float32)/16
                with torch.inference_mode():relative=model.infer_image(left,input_size=518)
            matcher,_=build_matcher('sgbm',c);dr=matcher.compute(rg[:,::-1].copy(),lg[:,::-1].copy()).astype(np.float32)[:,::-1].copy()/16
            lr,photo,right_ok=consistency(d,dr,lg,rg,c);valid=usable(d,c);trusted=valid&right_ok&(lr<=1)
            gradient=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8)
            proposed,fit=anchored(relative,d,trusted&(gradient<2),c);fits.append({'scene':scene,**fit})
            role='previous5' if scene in SCENES else 'additional10'
            vv={'sgbm':d,'nearest_holes':np.where(valid,d,nearest_fill(d,valid)),'row_background_holes':row_fill(d,valid),
                'nearest_trusted':np.where(trusted,d,nearest_fill(d,trusted))}
            if proposed is not None:
                vv['C4_holes_flat']=np.where(valid,d,proposed);vv['C4_unreliable_flat']=np.where(trusted,d,proposed)
            truth=np.isfinite(gt)&(gt>0);good=truth&valid;errors=np.abs(d[good]-gt[good]);curves={}
            for signal,score in [('LR',lr),('LR_photo',lr+.05*photo)]:
                curves[signal]={str(f):{'expected_tie_randomized_MAE_px':expected_risk(errors,score[good],f),
                    'same_coverage_random_expected_MAE_px':float(np.mean(errors)),
                    'absolute_GT_coverage':float(int(len(errors)*f)/truth.sum())} for f in [.9,.75,.5]}
            risks.append({'scene':scene,'role':role,'curves':curves})
            for name,q in vv.items():records.append({'scene':scene,'role':role,'variant':name,**metric(q,gt,c,d)})
            np.savez_compressed(folder/'arrays'/f'{scene}.npz',sgbm=d,relative=relative,trusted=trusted,proposed=proposed)
            def color(q):
                z=cv2.applyColorMap(np.uint8(np.clip(q/c['ndisp'],0,1)*255),cv2.COLORMAP_INFERNO);z[~usable(q,c)]=(255,0,255);return z
            if proposed is not None:
                show=['sgbm','nearest_holes','C4_holes_flat','C4_unreliable_flat'];cv2.imwrite(str(folder/f'{scene}_controls.jpg'),np.hstack([label(left,scene+' RGB'),label(color(gt),'GT disparity')]+[label(color(vv[n]),n) for n in show]))
            print(json.dumps({'scene':scene,'seconds':time.perf_counter()-start}),flush=True)
        summary={}
        for name in sorted({r['variant'] for r in records}):
            summary[name]={}
            for role in ['all15','previous5','additional10']:
                rr=[r for r in records if r['variant']==name and (role=='all15' or r['role']==role)]
                sm={'scene_count':len(rr)}
                for key in ['coverage','MAE_px','depth_AbsRel','common_MAE_px','reference_common_MAE_px','added_coverage','added_MAE_px','added_depth_AbsRel']:
                    v=[r[key] for r in rr if r[key] is not None];sm[key]=float(np.mean(v)) if v else None
                summary[name][role]=sm
        write_csv(folder/'per_scene.csv',records)
        finish_run(folder,meta,{'summary':summary,'reliability_curves':risks,'anchor_fits':fits,'elapsed_seconds':time.perf_counter()-start,
            'limits':'fixed-rule development expansion; elementary controls have same final coverage. Report overlap and added errors separately. No official test or statistical significance claim'})
        print(json.dumps(summary,indent=2),flush=True)
    except Exception:
        import traceback
        meta.update(status='failed',error=traceback.format_exc(),ended_utc=stamp());dump(folder/'run.json',meta);event('run_failed',name=meta['name'],error=meta['error']);raise
if __name__=='__main__':main()
