"""Supplement development predictions with native confidence and flip inference."""
from __future__ import annotations
import argparse, traceback
from common import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='gpu-001');ap.add_argument('--subset',choices=['initial','extension','all'],default='initial');ap.add_argument('--reuse');args=ap.parse_args()
    m=manifest();ids=sorted(m['explore_ids']+m['check_ids']) if args.subset=='initial' else m['extension_ids']
    if args.subset=='all':ids=sorted(m['explore_ids']+m['check_ids']+m['extension_ids'])
    folder,meta=start_run(args.name,['A3','B2'],{'subset':args.subset,'ids':ids,'official_precision':'unchanged infer RGB-only CUDA FP16','native_score_direction':'estimated scale-invariant log error: high means worse; fixed README convention'})
    try:
        import torch
        sys.path.insert(0,str(ROOT/'sources/repositories/unidepth'))
        from unidepth.models import UniDepthV2
        assert torch.cuda.is_available()
        model=UniDepthV2.from_pretrained(str(ROOT/'sources/checkpoints/unidepth-v2-vits14')).cuda().eval()
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter();stats=[]
        (folder/'arrays').mkdir()
        for idx,rgb,g,old in rows(ids):
            t=torch.from_numpy(rgb.copy()).permute(2,0,1)
            oldfile=OUT/args.reuse/'arrays'/f'{idx:04d}.npz' if args.reuse else None
            with torch.inference_mode():
                if oldfile and oldfile.exists():
                    reused=np.load(oldfile);depth=reused['depth'];score=reused['confidence']
                else:
                    native=model.infer(t);depth=native['depth'].detach().float().cpu().numpy().squeeze();score=native['confidence'].detach().float().cpu().numpy().squeeze()
                flipped=model.infer(t.flip(-1))
            flip=flipped['depth'].detach().float().cpu().numpy().squeeze()[:,::-1].copy()
            assert depth.shape==score.shape==flip.shape==old.shape
            assert all(np.isfinite(a).all() for a in [depth,score,flip])
            diff=float(np.mean(np.abs(depth-old)/np.maximum(old,.001)))
            if diff>.001:raise ValueError(f'baseline rerun changed more than 0.1% at {idx}: {diff}')
            flip_score=flipped['confidence'].detach().float().cpu().numpy().squeeze()[:,::-1].copy()
            np.savez_compressed(folder/'arrays'/f'{idx:04d}.npz',depth=depth,confidence=score,flip=flip,flip_confidence=flip_score)
            stats.append({'id':idx,'baseline_mean_relative_difference':diff,'confidence_min':float(score.min()),'confidence_max':float(score.max()),'confidence_std':float(score.std())})
            if len(stats)%16==0:print(json.dumps({'done':len(stats),'total':len(ids),'seconds':time.perf_counter()-started}),flush=True)
        result={'count':len(stats),'elapsed_seconds':time.perf_counter()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'native_score_direction':'high is worse; per-image relative ranking, not calibrated probability','stats':stats}
        finish_run(folder,meta,result);print(json.dumps({k:v for k,v in result.items() if k!='stats'}),flush=True)
    except Exception:
        meta.update(status='failed',error=traceback.format_exc(),ended_utc=stamp());dump(folder/'run.json',meta);event('run_failed',name=args.name,error=meta['error']);raise
if __name__=='__main__':main()
