"""Same-input DAv2 complementarity; align to baseline inverse depth, never GT."""
from common import *
from local_pilots import local_metrics, label, color_depth
def align(relative,p,score,reliable_only):
    x=relative[::4,::4].ravel().astype(np.float64);y=(1/np.maximum(p[::4,::4],.001)).ravel().astype(np.float64)
    keep=np.ones(len(x),bool)
    if reliable_only:keep=score[::4,::4].ravel()<=np.median(score)
    X=np.column_stack([x[keep],np.ones(keep.sum())]);target=y[keep];beta=np.linalg.lstsq(X,target,rcond=None)[0]
    for _ in range(3):
        residual=X@beta-target;scale=max(float(np.median(np.abs(residual))),1e-5);weights=np.minimum(1.,1.5*scale/np.maximum(np.abs(residual),1e-8))
        beta=np.linalg.lstsq(X*np.sqrt(weights[:,None]),target*np.sqrt(weights),rcond=None)[0]
    if beta[0]<=0:raise ValueError('inverse-depth scale nonpositive; convention or complementarity requires investigation')
    inverse=(beta[0]*relative+beta[1]).astype(np.float32)
    return np.clip(inverse,.001,1000),{'inverse_slope':float(beta[0]),'inverse_offset':float(beta[1]),'nonpositive_fraction_before_clip':float(np.mean(inverse<=0))}
def main():
    m=manifest();explore=set(m['explore_ids']);roles={i:'explore' if i in explore else ('check' if i in m['check_ids'] else 'extension') for i in m['explore_ids']+m['check_ids']+m['extension_ids']};ids=sorted(roles)
    asset=json.loads((OUT/'dav2-assets.json').read_text());assert asset['status']=='ready'
    folder,meta=start_run('dav2-001',['B3'],{'ids':ids,'explore_ids':sorted(explore),'source_ref':asset['code_ref'],'checkpoint_sha256':asset['checkpoint_sha256'],'input_size':518,'precision':'FP32 official infer_image BGR','alignment':'robust affine relative inverse depth -> baseline inverse depth, no GT alignment'})
    import torch
    sys.path.insert(0,str(ROOT/'sources/repositories/depth-anything-v2-pilot'))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384]);model.load_state_dict(torch.load(ROOT/asset['checkpoint'],map_location='cpu',weights_only=True),strict=True);model.cuda().eval()
    (folder/'arrays').mkdir();rec={};fits=[];start=time.perf_counter()
    for idx,rgb,g,p in rows(ids):
        with torch.inference_mode():relative=model.infer_image(rgb[:,:,::-1].copy(),input_size=518)
        assert relative.shape==p.shape and np.isfinite(relative).all()
        np.save(folder/'arrays'/f'{idx:04d}.npy',relative)
        score=np.load(OUT/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence'];vv={'baseline':p}
        for reliable in [False,True]:
            inv,fit=align(relative,p,score,reliable);tag='reliable' if reliable else 'all';fits.append({'id':idx,'anchors':tag,**fit})
            vv[f'DA_aligned_{tag}']=1/inv
            for mix in [.1,.25,.5]:vv[f'blend_{tag}_{mix}']=1/((1-mix)/p+mix*inv)
            mask=cv2.GaussianBlur((score>=np.quantile(score,.75)).astype(np.float32),(5,5),1)
            vv[f'gate_{tag}']=1/((1-.5*mask)/p+.5*mask*inv)
        for name,q in vv.items():rec.setdefault(name,[]).append({'id':idx,'role':roles[idx],**local_metrics(q,g)})
        if idx in sorted(m['check_ids'])[:3]:
            sheet=np.hstack([label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID {idx} RGB'),label(color_depth(g),'GT 0-10m'),label(color_depth(p),'UniDepth'),label(color_depth(vv['DA_aligned_all']),'DA aligned without GT'),label(color_depth(vv['blend_all_0.25']),'25% inverse blend')]);cv2.imwrite(str(folder/f'example_{idx:04d}.jpg'),sheet)
        if len(fits)%32==0:print(json.dumps({'done':len(fits)//2,'total':len(ids),'seconds':time.perf_counter()-start}),flush=True)
    summary={}
    for name,rr in rec.items():
        summary[name]={}
        for role in ['explore','check','extension']:
            selected=[x for x in rr if x['role']==role];s=aggregate(selected)
            for key in ['edge_AbsRel','interior_AbsRel']:s[key]=float(np.mean([x[key] for x in selected if x[key] is not None]))
            summary[name][role]=s
        write_csv(folder/f'{name}.csv',rr)
    chosen=min([n for n in rec if n!='baseline' and not n.startswith('DA_aligned')],key=lambda n:summary[n]['explore']['AbsRel'])
    finish_run(folder,meta,{'summary':summary,'selected_on_explore_only':chosen,'alignment_parameters':fits,'GT_used_for_alignment':False,'elapsed_seconds':time.perf_counter()-start,'scope':'exploratory development comparison; not final test or proof of general superiority'})
    print(json.dumps({'selected':chosen,'baseline':summary['baseline'],'selected_metrics':summary[chosen],'DA_aligned_all':summary['DA_aligned_all']},indent=2),flush=True)
if __name__=='__main__':main()
