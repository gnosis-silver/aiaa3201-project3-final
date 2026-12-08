"""Exploratory blur and video pilots; renderer/temporal proxies are not optical GT."""
from common import *
from local_pilots import label, color_depth
def mean_or_none(a):return float(np.mean(a)) if np.size(a) else None
def blur_pair(rgb,p,g,sigma):
    image=rgb.astype(np.float32)/255;focus=float(np.quantile(crop(p),.35));alpha=1/(1+np.exp(np.clip((p-focus)/.12,-30,30)));bg=1-alpha
    gaussian=lambda a:cv2.GaussianBlur(a,(0,0),sigma)
    ordinary=gaussian(image);den=gaussian(bg);protected=gaussian(image*bg[:,:,None])/np.maximum(den[:,:,None],1e-4)
    protected=np.where((den>.01)[:,:,None],protected,ordinary)
    naive=alpha[:,:,None]*image+bg[:,:,None]*ordinary
    safe=alpha[:,:,None]*image+bg[:,:,None]*protected
    valid=valid_gt(g);gt_fore=(g<=focus)&valid;gt_background=(g>focus+.12)&valid
    band=cv2.dilate(gt_fore.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)&gt_background
    evalmask=np.zeros(p.shape,bool);evalmask[ROW_START:ROW_STOP,COL_START:COL_STOP]=True;band&=evalmask
    # Attribute foreground kernel weight, not real optical image quality.
    naive_leak=bg*gaussian(gt_fore.astype(np.float32))
    safe_leak=bg*gaussian(gt_fore.astype(np.float32)*bg)/np.maximum(den,1e-4)
    safe_leak=np.where(den>.01,safe_leak,naive_leak)
    fg=gt_fore&evalmask
    records={
      'focus_from_prediction_m':focus,'sigma_px':sigma,'GT_background_band_pixels':int(band.sum()),
      'naive_foreground_kernel_weight_in_GT_background':mean_or_none(naive_leak[band]),
      'protected_foreground_kernel_weight_in_GT_background':mean_or_none(safe_leak[band]),
      'naive_GT_foreground_RGB_change':mean_or_none(np.abs(naive-image)[fg]),
      'protected_GT_foreground_RGB_change':mean_or_none(np.abs(safe-image)[fg]),
      'protected_fallback_fraction':float(np.mean(den<=.01)),
      'relative_image_change_between_compositors':float(np.mean(np.abs(safe-naive)))}
    return np.uint8(np.clip(naive,0,1)*255),np.uint8(np.clip(safe,0,1)*255),records
def app():
    m=manifest();ids=m['explore_ids'][:8]+m['check_ids'][:8]+m['extension_ids'][:8]
    folder,meta=start_run('application-001',['A6'],{'ids':ids,'focus':'prediction crop 35th percentile, fixed between renderers','blur_sigma_px':[8,16],'depth_input':'unchanged UniDepth','scope':'renderer-defined kernel attribution proxy, not real optical GT or a final quality score'})
    records=[]
    for idx,rgb,g,p in rows(ids):
        for sigma in [8,16]:
            naive,protected,r=blur_pair(rgb,p,g,sigma);records.append({'id':idx,'role':'explore' if idx in m['explore_ids'] else ('check' if idx in m['check_ids'] else 'extension'),**r})
            if sigma==16:
                delta=cv2.applyColorMap(np.uint8(np.clip(np.mean(np.abs(protected.astype(float)-naive),axis=2)/64,0,1)*255),cv2.COLORMAP_MAGMA)
                sheet=np.hstack([label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID {idx} RGB'),label(color_depth(p),'same input depth'),label(cv2.cvtColor(naive,cv2.COLOR_RGB2BGR),'naive blur sigma16'),label(cv2.cvtColor(protected,cv2.COLOR_RGB2BGR),'protected same sigma16'),label(delta,'compositor difference')]);cv2.imwrite(str(folder/f'example_{idx:04d}.jpg'),sheet)
    summary={}
    for role in ['explore','check','extension']:
        rr=[r for r in records if r['role']==role];summary[role]={'case_count':len(rr)}
        for key in ['naive_foreground_kernel_weight_in_GT_background','protected_foreground_kernel_weight_in_GT_background','naive_GT_foreground_RGB_change','protected_GT_foreground_RGB_change','relative_image_change_between_compositors']:
            vv=[r[key] for r in rr if r[key] is not None];summary[role][key]=mean_or_none(vv)
    write_csv(folder/'per_case.csv',records);finish_run(folder,meta,{'summary':summary,'interpretation':'kernel leakage attribution is a controlled diagnostic, not optical ground truth; same focus/depth/blur strength for both','no_defocus_accuracy_claim':True})
    print(json.dumps({'application':summary},indent=2),flush=True)
def load_array(path):
    with np.load(path,allow_pickle=False) as a:
        return next(a[k].copy() for k in ['depths','depth','prediction','predictions'] if k in a.files)
def video(name='video-001'):
    source=ROOT/'sources/repositories/video-depth-anything/assets/example_videos/davis_rollercoaster.mp4'
    assert sha(source)=='7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8'
    cap=cv2.VideoCapture(str(source));frames=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        frames.append(cv2.resize(f,(320,180)))
    cap.release();assert len(frames)==70
    folder,meta=start_run(name,['B4'],{'source_sha256':sha(source),'frames':70,'fps':24,'analysis_resolution':[320,180],'no_GT':True,'normalization':'one 1st-99th percentile range per original whole clip, fixed for all variants','weights':[.25,.5,.75]})
    gray=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in frames];gridx,gridy=np.meshgrid(np.arange(320,dtype=np.float32),np.arange(180,dtype=np.float32));warps=[];masks=[]
    for t in range(1,70):
        back=cv2.calcOpticalFlowFarneback(gray[t],gray[t-1],None,.5,3,15,3,5,1.2,0)
        forward=cv2.calcOpticalFlowFarneback(gray[t-1],gray[t],None,.5,3,15,3,5,1.2,0)
        mx=gridx+back[:,:,0];my=gridy+back[:,:,1]
        remap=lambda a:cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        consistent=np.linalg.norm(back+remap(forward),axis=2)<1.
        photo=np.abs(gray[t].astype(float)-remap(gray[t-1]).astype(float))<20
        masks.append(consistent&photo&(mx>=0)&(mx<319)&(my>=0)&(my<179));warps.append((mx,my))
    inputs={'dav2':ROOT/'outputs/part2/part2b_video/raw_predictions/dav2/part1b-001/predictions.npz','vda':ROOT/'outputs/part2/part2b_video/baseline-001/raw_depths.npz'};summaries={}
    for model,path in inputs.items():
        raw=load_array(path);assert len(raw)==70
        raw=np.array([cv2.resize(x,(320,180)) for x in raw],np.float32);lo,hi=np.quantile(raw,[.01,.99]);raw=((raw-lo)/(hi-lo)).astype(np.float32)
        variants={'baseline':raw}
        for w in [.25,.5,.75]:
            naive=raw.copy();motion=raw.copy()
            for t in range(1,70):
                naive[t]=(1-w)*raw[t]+w*naive[t-1]
                mx,my=warps[t-1];previous=cv2.remap(motion[t-1],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                gate=w*masks[t-1].astype(np.float32);motion[t]=raw[t]*(1-gate)+previous*gate
            variants[f'naive_{w}']=naive;variants[f'motion_{w}']=motion
        summaries[model]={}
        for name,array in variants.items():
            residual=[]
            for t in range(1,70):
                mx,my=warps[t-1];prior=cv2.remap(array[t-1],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT);residual.extend(np.abs(array[t]-prior)[masks[t-1]][::8].tolist())
            grad=np.mean([np.mean(np.hypot(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1))) for x in array])
            summaries[model][name]={'motion_corresponded_temporal_L1_proxy':float(np.mean(residual)),'p95_temporal_proxy':float(np.quantile(residual,.95)),
                'mean_change_from_original':float(np.mean(np.abs(array-raw))),'p95_change_from_original':float(np.quantile(np.abs(array-raw),.95)),'spatial_gradient':float(grad)}
        writer=cv2.VideoWriter(str(folder/f'{model}_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(1280,208))
        assert writer.isOpened()
        for t in range(70):
            tiles=[]
            for name,a in [('RGB',None),('original',raw),('naive_0.5',variants['naive_0.5']),('motion_0.5',variants['motion_0.5'])]:
                frame=frames[t] if a is None else cv2.applyColorMap(np.uint8(np.clip(a[t],0,1)*255),cv2.COLORMAP_INFERNO)
                tile=np.zeros((208,320,3),np.uint8);tile[28:]=frame;cv2.putText(tile,f'{model} {name} frame{t}',(4,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1);tiles.append(tile)
            sheet=np.hstack(tiles);writer.write(sheet)
            if t in [0,20,40,69]:cv2.imwrite(str(folder/f'{model}_frame_{t:02d}.jpg'),sheet)
        writer.release()
        cap=cv2.VideoCapture(str(folder/f'{model}_comparison.mp4'));count=0
        while cap.read()[0]:count+=1
        cap.release();assert count==70
    finish_run(folder,meta,{'summary':summaries,'flow_valid_fraction':float(np.mean(masks)),'limits':'flow and smoothness proxies do not prove correctness; smoothing inherently reduces variation; check RGB motion, blur/lag and qualitative need','rendered_videos_decoded_frames':70})
    print(json.dumps({'video':summaries},indent=2),flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--video-only',action='store_true');ap.add_argument('--video-name',default='video-001');args=ap.parse_args()
    if not args.video_only:app()
    video(args.video_name)
