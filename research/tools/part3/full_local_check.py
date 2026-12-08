"""One fixed-recipe expansion after conflicting pilot checks; no recipe tuning."""
from common import *
from local_pilots import guided, local_metrics

def main():
    m=manifest();ids=sorted(m['development_ids']);previous=set(m['explore_ids']+m['check_ids']+m['extension_ids'])
    folder,meta=start_run('local-full-001',['A4','A5','B2'],{
        'reason':'32-image check and 64-image extension gave conflicting flip results; fixed recipes, single full-development expansion',
        'ids':ids,'recipes':{'A4':'self-guided r3 eps.001','A5':'gray RGB guided r3 eps.001','B2':'harmonic mean of original and mapped-back flip'},
        'selection':'fixed before expansion; no new parameter choices','not_fresh_final_test':True})
    import torch
    sys.path.insert(0,str(ROOT/'sources/repositories/unidepth'))
    from unidepth.models import UniDepthV2
    model=UniDepthV2.from_pretrained(str(ROOT/'sources/checkpoints/unidepth-v2-vits14')).cuda().eval()
    (folder/'flips').mkdir();records={};start=time.perf_counter();new_count=0
    try:
        for k,(idx,rgb,g,p) in enumerate(rows(ids),1):
            cache=OUT/'gpu-002/arrays'/f'{idx:04d}.npz'
            if cache.exists():
                with np.load(cache,allow_pickle=False) as a:fl=a['flip'].copy()
            else:
                t=torch.from_numpy(rgb.copy()).permute(2,0,1)
                with torch.inference_mode():out=model.infer(t.flip(-1))
                fl=out['depth'].detach().float().cpu().numpy().squeeze()[:,::-1].copy()
                np.save(folder/'flips'/f'{idx:04d}.npy',fl);new_count+=1
            assert fl.shape==p.shape and np.isfinite(fl).all() and np.min(fl)>0
            vv={'baseline':p,'A4_self':guided(p/10,p,3,.001),
                'A5_gray':guided(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255,p,3,.001),
                'B2_harmonic':2/(1/p+1/fl)}
            for name,q in vv.items():records.setdefault(name,[]).append({'id':idx,'fold':int(m['fold_by_id'][str(idx)]),'group':m['group_by_id'][str(idx)],'prior_local_pilot':idx in previous,**local_metrics(q,g)})
            if k%50==0:print(json.dumps({'done':k,'total':795,'new_flip_inferences':new_count,'seconds':time.perf_counter()-start}),flush=True)
        summary={};paired={}
        for name,rr in records.items():
            summary[name]={}
            for label,ss in [('all',rr),('previous160',[x for x in rr if x['prior_local_pilot']]),('additional635',[x for x in rr if not x['prior_local_pilot']])]:
                sm=aggregate(ss)
                for key in ['edge_AbsRel','interior_AbsRel']:sm[key]=float(np.mean([x[key] for x in ss if x[key] is not None]))
                summary[name][label]=sm
            summary[name]['fold_AbsRel']={str(f):float(np.mean([x['AbsRel'] for x in rr if x['fold']==f])) for f in range(5)}
            write_csv(folder/f'{name}.csv',rr)
            if name!='baseline':
                delta=np.array([r['AbsRel']-b['AbsRel'] for r,b in zip(rr,records['baseline'])]);groups={}
                for r,d in zip(rr,delta):groups.setdefault(r['group'],[]).append(float(d))
                gd={g:float(np.mean(dd)) for g,dd in groups.items()}
                paired[name]={'improved_images':int(np.sum(delta<0)),'worsened_images':int(np.sum(delta>0)),
                    'mean_AbsRel_change':float(delta.mean()),'p95_image_AbsRel_change':float(np.quantile(delta,.95)),
                    'group_equal_mean_change':float(np.mean(list(gd.values()))),'improved_groups':sum(d<0 for d in gd.values()),
                    'group_count':len(gd),'group_changes':gd}
        result={'summary':summary,'paired':paired,'new_flip_inferences':new_count,'reused_flips':795-new_count,
            'elapsed_seconds':time.perf_counter()-start,'scope':'fixed-recipe development expansion, prompted by previous check feedback; not independent final test or significance'}
        finish_run(folder,meta,result)
        print(json.dumps({k:v for k,v in result.items() if k!='paired'},indent=2),flush=True)
    except Exception:
        import traceback
        meta.update(status='failed',error=traceback.format_exc(),ended_utc=stamp());dump(folder/'run.json',meta);event('run_failed',name=meta['name'],error=meta['error']);raise
if __name__=='__main__':main()
