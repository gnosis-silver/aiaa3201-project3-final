"""Explicit development-only additional inference, immutable separate outputs."""
from core import *
import argparse
import h5py

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--model',choices=['dav2','multires'],required=True);ap.add_argument('--full',action='store_true');args=ap.parse_args()
    ids=manifest()['development_ids'] if args.full else manifest()['local160_ids']
    if args.model=='dav2':ids=[i for i in ids if not (previous.PILOTS/'dav2-001/arrays'/f'{i:04d}.npy').exists()]
    legacy.assert_development(ids)
    if args.model=='dav2':
        asset=json.loads((previous.PILOTS/'dav2-assets.json').read_text());checkpoint=ROOT/asset['checkpoint']
        assert sha(checkpoint)==asset['checkpoint_sha256']
        info=dict(model='DAv2vits',code_ref=asset['code_ref'],checkpoint_sha256=sha(checkpoint),size=518)
    else:
        cp=ROOT/'sources/checkpoints/unidepth-v2-vits14'
        info=dict(model='UniDepthV2vits14',resolution_levels=[2,8],checkpoint_sha256={f.name:sha(f) for f in cp.iterdir() if f.is_file()},
                  official_source_ref='8d8cfe4c7ee15297099983607febf0d4f32eb3d6',precision='official infer CUDA FP16 autocast')
    folder,meta=start(args.name,'structure',dict(ids=ids,additional_inference=info,ground_truth_read=False,no_test_access=True))
    try:
        import torch
        torch.set_num_threads(2);assert torch.cuda.is_available()
        if args.model=='dav2':
            sys.path.insert(0,str(ROOT/'sources/repositories/depth-anything-v2-pilot'))
            from depth_anything_v2.dpt import DepthAnythingV2
            model=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True);model.cuda().eval()
            modes=['relative']
        else:
            sys.path.insert(0,str(ROOT/'sources/repositories/unidepth'))
            from unidepth.models import UniDepthV2
            model=UniDepthV2.from_pretrained(str(cp)).cuda().eval();modes=['level2','level8']
        for mode in modes:(folder/mode).mkdir()
        rows=[];torch.cuda.reset_peak_memory_stats();total_start=time.perf_counter()
        with h5py.File(legacy.DATA,'r') as f:
            for n,idx in enumerate(ids):
                rgb=f['images'][int(idx)].transpose(2,1,0)
                for mode in modes:
                    t=time.perf_counter()
                    with torch.inference_mode():
                        if args.model=='dav2':q=model.infer_image(rgb[:,:,::-1].copy(),input_size=518)
                        else:
                            model.resolution_level=int(mode[-1]);tensor=torch.from_numpy(rgb.copy()).permute(2,0,1)
                            q=model.infer(tensor)['depth'].detach().float().cpu().numpy().squeeze()
                    torch.cuda.synchronize();q=np.asarray(q,dtype=np.float32)
                    assert q.shape==(480,640) and np.isfinite(q).all()
                    target=folder/mode/f'{int(idx):04d}.npy';np.save(target,q)
                    rows.append(dict(id=int(idx),mode=mode,seconds=time.perf_counter()-t,sha256=sha(target),shape=list(q.shape)))
                if n%50==0:print(json.dumps(dict(model=args.model,done=n+1,total=len(ids),seconds=time.perf_counter()-total_start)),flush=True)
        csvout(folder/'per_image.csv',rows)
        finish(folder,meta,dict(count=len(ids),modes=modes,elapsed_seconds=time.perf_counter()-total_start,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),no_GT_read=True,no_test_access=True))
        print(json.dumps(dict(done=len(ids),seconds=time.perf_counter()-total_start)),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
