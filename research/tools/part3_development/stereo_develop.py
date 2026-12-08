"""Full trainQ development, leave scene-family-out configuration choices."""
from dev_core import *
from stereo_complete import complete,usable,nearest_fill,row_fill
import argparse
import os
sys.path.insert(0, str(Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4])) / "src"))
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration

CONFIGS={}
for balance in [0.,.25,.5,1.]:
    for huber in [.75,1.5,3.]:CONFIGS[f'anchor_b{balance}_h{huber}']=dict(balance=balance,huber=huber,gradient=2.,iterations=12)
for balance in [0.,.5]:
    for steps in [12,40,100]:
        for strength in [.25,.5,1.]:
            CONFIGS[f'residual_b{balance}_n{steps}_s{strength}']=dict(balance=balance,huber=1.5,gradient=2.,iterations=12,
                residual=dict(steps=steps,strength=strength,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4))

def family(scene):
    for prefix in ['Motorcycle','Piano','Playtable']:
        if scene.startswith(prefix):return prefix
    return scene
def metric(q,gt,calib,reference):
    truth=np.isfinite(gt)&(gt>0);valid=truth&usable(q,calib);old=truth&usable(reference,calib);holes=truth&~old
    e=np.abs(q-gt)
    def avg(x,m):return float(np.mean(x[m])) if m.any() else None
    r=dict(coverage=float(valid.sum()/truth.sum()),MAE_px=avg(e,valid),RMSE_px=float(np.sqrt(np.mean(e[valid]**2))),
           added_MAE_px=avg(e,holes&valid),common_MAE_px=avg(e,old&valid),added_pixels=int((holes&valid).sum()),common_pixels=int((old&valid).sum()),GT_pixels=int(truth.sum()))
    dist=distance_transform_edt(~usable(reference,calib))
    for lo,hi in [(0,4),(4,16),(16,np.inf)]:r[f'hole_distance_{lo}_{hi}_MAE']=avg(e,holes&valid&(dist>lo)&(dist<=hi))
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stereo-001');ap.add_argument('--refine',action='store_true');ap.add_argument('--advanced',action='store_true');args=ap.parse_args()
    if args.refine:
        CONFIGS.clear()
        for balance in [0.,.5]:
            CONFIGS[f'anchor_b{balance}']=dict(balance=balance,huber=1.5,gradient=2.,iterations=12)
            for steps in [100,250,600]:
                for strength in [.75,1.,1.25]:
                    CONFIGS[f'residual_b{balance}_n{steps}_s{strength}']=dict(balance=balance,huber=1.5,gradient=2.,iterations=12,
                        residual=dict(steps=steps,strength=strength,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4))
        for depth_sigma,color_sigma,support in [(1.,.08,.05),(6.,.25,.05),(3.,.15,.02),(3.,.15,.1)]:
            CONFIGS[f'residual_d{depth_sigma}_c{color_sigma}_p{support}']=dict(balance=.5,huber=1.5,gradient=2.,iterations=12,
                residual=dict(steps=250,strength=1.,depth_sigma=depth_sigma,color_sigma=color_sigma,downsample=3,support=support,clip_mad=4))
    if args.advanced:
        CONFIGS.clear()
        CONFIGS['anchor_balanced']=dict(balance=.5,huber=1.5,gradient=2.,iterations=12)
        for steps in [600,1500,4000]:
            for strength in [1.,1.25,1.5]:
                CONFIGS[f'residual_n{steps}_s{strength}']=dict(balance=.5,huber=1.5,gradient=2.,iterations=12,
                    residual=dict(steps=steps,strength=strength,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4))
        for screen in [.0005,.005,.05]:
            for strength in [.75,1.,1.25]:
                CONFIGS[f'residual_screen{screen}_s{strength}']=dict(balance=.5,huber=1.5,gradient=2.,iterations=12,
                    residual=dict(method='screened',screen=screen,strength=strength,depth_sigma=3.,color_sigma=.15,downsample=3,anchor_weight=1.,clip_mad=4))
    scenes=sorted(p.stem for p in (PILOTS/'stereo-002/arrays').glob('*.npz'))
    folder,meta=start(args.name,'stereo',dict(scenes=scenes,configs=CONFIGS,grouping='leave one scene family out',runtime_GT=False,original_valid_unchanged=True))
    try:
        rows=[];fits=[];inputs=[];(folder/'arrays').mkdir()
        for scene in scenes:
            source=ROOT/'sources/datasets/middlebury-pilot';data=source/'data'/scene;cache=PILOTS/'stereo-002/arrays'/f'{scene}.npz'
            a=np.load(cache,allow_pickle=False);d=a['sgbm'];relative=a['relative'];trusted=a['trusted'].astype(bool)
            rgb=cv2.cvtColor(cv2.imread(str(data/'im0.png')),cv2.COLOR_BGR2RGB);calib=parse_middlebury_calibration(data/'calib.txt');gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze();valid=usable(d,calib)
            inputs.append(dict(scene=scene,cache_sha256=legacy.sha(cache),calib_sha256=legacy.sha(data/'calib.txt')))
            vv=dict(sgbm=d,old_mono=np.where(valid,d,a['proposed']),nearest=np.where(valid,d,nearest_fill(d,valid)),row=row_fill(d,valid))
            t=time.perf_counter()
            for name,cfg in CONFIGS.items():
                q,info=complete(rgb,d,relative,trusted,calib,cfg);vv[name]=q;fits.append(dict(scene=scene,variant=name,**info))
            for name,q in vv.items():rows.append(dict(scene=scene,family=family(scene),variant=name,**metric(q,gt,calib,d)))
            np.savez_compressed(folder/'arrays'/f'{scene}.npz',**{k:v for k,v in vv.items() if k!='sgbm'})
            print(json.dumps(dict(scene=scene,seconds=time.perf_counter()-t)),flush=True)
        csvout(folder/'per_scene.csv',rows);dump(folder/'fits.json',fits);dump(folder/'inputs.json',inputs)
        summaries={name:{k:float(np.mean([r[k] for r in rows if r['variant']==name and r[k] is not None])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']} for name in ['sgbm','old_mono','nearest','row',*CONFIGS]}
        chosen={};cvrows=[]
        pools=dict(anchor=['old_mono']+[k for k in CONFIGS if k.startswith('anchor')],residual=['old_mono']+[k for k in CONFIGS if k.startswith('residual')],combined=['old_mono',*CONFIGS])
        for fam in sorted(set(family(s) for s in scenes)):
            chosen[fam]={}
            for kind,pool in pools.items():
                scores={k:float(np.mean([r['MAE_px'] for r in rows if r['variant']==k and r['family']!=fam])) for k in pool};best=min(scores,key=scores.get);chosen[fam][kind]=best
                cvrows.extend(dict(r,variant='selected_'+kind,selected=best) for r in rows if r['variant']==best and r['family']==fam)
        csvout(folder/'leave_family_out.csv',cvrows)
        for kind in pools:
            rr=[r for r in cvrows if r['variant']=='selected_'+kind];summaries['selected_'+kind]={k:float(np.mean([r[k] for r in rr])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']}
        best=min(['old_mono',*CONFIGS],key=lambda k:summaries[k]['MAE_px']);dump(folder/'selection.json',dict(selected=best,config=CONFIGS.get(best),basis='all15 development after leave-family-out audit',leave_family_out=chosen))
        finish(folder,meta,dict(summary=summaries,selected_all_development=best,leave_family_out=chosen,original_valid_unchanged=True,
             limits='All15 previously observed trainQ development, not final test; stereo adds inputs and cannot replace NYU RGB-only result.'))
        print(json.dumps(dict(best=best,summary=summaries),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
from scipy.ndimage import distance_transform_edt
if __name__=='__main__':main()
