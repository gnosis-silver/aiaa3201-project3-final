"""Risk-controlled completion development, nested leave-family-out; read-only trainQ."""
from core import *
from stereo_runtime import prepare,apply_prepared,FIELDS,usable,nearest_fill
from stereo_develop import family,metric
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration
import argparse
import cv2

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stereo-001');ap.add_argument('--cache',type=Path);ap.add_argument('--refine',action='store_true');ap.add_argument('--samples',type=int,default=8192);args=ap.parse_args()
    scenes=sorted(p.stem for p in (previous.PILOTS/'stereo-002/arrays').glob('*.npz'))
    base_gates=['none','surrogate_soft','surrogate_strong','surrogate_signed','consensus','coherence','joint']
    gates=list(base_gates)
    if args.refine:gates+=['surrogate_floor','surrogate_sqrt','surrogate_sq','surrogate_cube','surrogate_global','surrogate_coherence','surrogate_consensus']
    ampgrid=np.linspace(0,4,81);mixes=[0,.25,.5,.75,1.]
    folder,meta=start(args.name,'stereo',dict(scenes=scenes,gates=gates,fields=FIELDS,
        selection=f'nested family leave-out; each scene equal weight; deterministic{args.samples} truth pixels for selection, full resolution final evaluation',
        input_surrogate='spatially withheld trusted SGBM, excludes withheld cells from both alignment and propagation',
        reference='stereo006 exact nested settings plus same-selection shared amplitude control',no_GT_runtime=True))
    try:
        cache=folder/'cache';cache.mkdir();source=ROOT/'sources/datasets/middlebury-pilot';allstats={};losses=[];configs=[]
        for field in FIELDS:
            for gate in gates:
                for mix in mixes if gate=='none' else [0]:
                    configs.append(dict(field=field,gate=gate,self_mix=mix))
        for i,s in enumerate(scenes):
            t=time.perf_counter();inp=previous.PILOTS/'stereo-002/arrays'/f'{s}.npz'
            with np.load(inp) as a:d=a['sgbm'];relative=a['relative'];trusted=a['trusted'].astype(bool)
            calib=parse_middlebury_calibration(source/'data'/s/'calib.txt')
            rgb=cv2.cvtColor(cv2.imread(str(source/'data'/s/'im0.png')),cv2.COLOR_BGR2RGB)
            gt=read_pfm(source/'gt'/s/'disp0GT.pfm').squeeze();truth=np.isfinite(gt)&(gt>0)
            if args.cache:
                with np.load(args.cache/f'{s}.npz') as c:
                    prep=dict(mono=c['mono'],fields={n:c['field_'+n] for n in FIELDS},valid=usable(d,calib),
                              gates={n:{g:c['gate_'+n+'_'+g] for g in base_gates} for n in FIELDS})
                allstats[s]=json.loads((args.cache/f'{s}.json').read_text())
            else:
                prep=prepare(rgb,d,relative,trusted,calib);allstats[s]=prep['signals']
                np.savez_compressed(cache/f'{s}.npz',mono=prep['mono'],**{'field_'+n:x for n,x in prep['fields'].items()},
                    **{'gate_'+n+'_'+g:x for n,dd in prep['gates'].items() for g,x in dd.items()})
                dump(cache/f'{s}.json',allstats[s])
            if args.refine:add_refined_gates(prep)
            rng=np.random.default_rng(SEED+i);ix=np.flatnonzero(truth);ix=rng.choice(ix,min(args.samples,len(ix)),replace=False)
            base=prep['mono'].ravel()[ix];target=gt.ravel()[ix];valid=prep['valid'].ravel()[ix];old=d.ravel()[ix]
            fallback=nearest_fill(d,prep['valid']).ravel()[ix]
            values=[]
            for config in configs:
                field,gate,mix=config['field'],config['gate'],config['self_mix']
                delta=prep['fields'][field].ravel()[ix]*prep['gates'][field][gate].ravel()[ix]
                selfa=allstats[s][field].get('self_amplitude',1.)
                a=(1-mix)*ampgrid+mix*selfa
                q=base[None]+a[:,None]*delta[None]
                q=np.where(np.isfinite(q)&(q>0)&(q+calib['doffs']>0),q,fallback[None])
                q=np.where(valid[None],old[None],q)
                values.append(np.mean(np.abs(q-target[None]),axis=1))
            losses.append(values)
            print(json.dumps(dict(stage='cache_and_surrogate',scene=s,done=i+1,total=len(scenes),seconds=time.perf_counter()-t)),flush=True)
            del prep,rgb,gt
        losses=np.asarray(losses);np.savez_compressed(folder/'selection_losses.npz',losses=losses,ampgrid=ampgrid,scenes=scenes)
        dump(folder/'surrogate_signals.json',allstats);dump(folder/'candidate_specs.json',configs)
        families=np.array([family(s) for s in scenes]);rows=[];choices={}
        plain=[i for i,c in enumerate(configs) if c['gate']=='none' and c['self_mix']==0]
        risk=[i for i,c in enumerate(configs) if c['gate']!='none']
        selfa=[i for i,c in enumerate(configs) if c['gate']=='none']
        # Explicit risk budgets avoid claiming only the best mean after trying all.
        pools=dict(shared=plain,local_risk=plain+risk,self_adaptive=selfa,all=list(range(len(configs))))
        def fit(train,candidates,harm=0.):
            score=losses[train].mean(0)
            if harm:
                base0=losses[train,plain[0],0]
                score=score+harm*np.maximum(losses[train]-base0[:,None,None]-.05,0).mean(0)
            block=score[candidates];ci,ai=np.unravel_index(np.argmin(block),block.shape)
            return candidates[ci],ai
        def select(train,candidates,harm):
            scores={j:[] for j in candidates}
            for inner in sorted(set(families[train])):
                tr=train&(families!=inner);va=train&(families==inner)
                for j in candidates:
                    ci,ai=fit(tr,[j],harm);vl=losses[va,j,ai]
                    if harm:vl=vl+harm*np.maximum(vl-losses[va,plain[0],0]-.05,0)
                    scores[j].extend(vl.tolist())
            best=min(scores,key=lambda j:np.mean(scores[j]));return fit(train,[best],harm)
        for outer in sorted(set(families)):
            train=families!=outer;chosen={}
            for pool,indices in pools.items():
                for harm in [0.,.5]:
                    ci,ai=select(train,indices,harm);config=dict(configs[ci],amplitude=float(ampgrid[ai]));chosen[pool+f'_harm{harm}']=config
            choices[outer]=chosen
        oldresult=json.loads((OLD/'stereo-006/result.json').read_text())
        for i,s in enumerate(scenes):
            inp=previous.PILOTS/'stereo-002/arrays'/f'{s}.npz'
            with np.load(inp) as a:d=a['sgbm']
            calib=parse_middlebury_calibration(source/'data'/s/'calib.txt');gt=read_pfm(source/'gt'/s/'disp0GT.pfm').squeeze()
            cp=args.cache if args.cache else cache
            with np.load(cp/f'{s}.npz') as c:
                prep=dict(mono=c['mono'],fields={n:c['field_'+n] for n in FIELDS},valid=usable(d,calib),
                    gates={n:{g:c['gate_'+n+'_'+g] for g in base_gates} for n in FIELDS})
            if args.refine:add_refined_gates(prep)
            methods=dict(choices[family(s)])
            old=oldresult['chosen'][family(s)];methods['old006_exact']=dict(field=old['field'],gate='none',amplitude=old['amplitude'],self_mix=0)
            methods['balanced_no_residual']=dict(field='heat4000',gate='none',amplitude=0,self_mix=0)
            with np.load(OLD/'stereo-001/arrays'/f'{s}.npz') as a:oldmono=a['old_mono']
            rows.append(dict(scene=s,family=family(s),variant='old_mono',**metric(oldmono,gt,calib,d)))
            for name,c in methods.items():
                a=(1-c['self_mix'])*c['amplitude']+c['self_mix']*allstats[s][c['field']].get('self_amplitude',1.)
                q=apply_prepared(prep,d,calib,c['field'],c['gate'],a)
                rows.append(dict(scene=s,family=family(s),variant=name,field=c['field'],gate=c['gate'],amplitude=a,**metric(q,gt,calib,d)))
        csvout(folder/'per_scene.csv',rows);dump(folder/'outer_choices.json',choices)
        summary={}
        oldmae={r['scene']:r['MAE_px'] for r in rows if r['variant']=='old006_exact'}
        for variant in sorted({r['variant'] for r in rows}):
            rr=[r for r in rows if r['variant']==variant];delta=[r['MAE_px']-oldmae[r['scene']] for r in rr]
            summary[variant]={k:float(np.mean([r[k] for r in rr])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']}
            summary[variant].update(improved_vs006=int(sum(v<-1e-6 for v in delta)),worse_vs006=int(sum(v>1e-6 for v in delta)),worst_change_vs006=float(max(delta)))
        chosen={}
        for name,indices in pools.items():
            for harm in [0.,.5]:
                ci,ai=select(np.ones(len(scenes),bool),indices,harm)
                chosen[name+f'_harm{harm}']=dict(configs[ci],amplitude=float(ampgrid[ai]))
        dump(folder/'deployment_candidates.json',chosen)
        finish(folder,meta,dict(summary=summary,deployment_candidates=chosen,cache=str((args.cache or cache).relative_to(ROOT)),
                               limits=f'All15 development; pseudo-anchor validation is surrogate, not hiddenGT. Exact006 baseline independently reproduced. Selection samples{args.samples}, final metrics full size.'))
        print(json.dumps(summary,indent=2),flush=True)
    except Exception:fail(folder,meta);raise

def add_refined_gates(prep):
    for field,dd in prep['gates'].items():
        g=dd['surrogate_strong']
        holes=~prep['valid'];avg=float(np.mean(g[holes])) if holes.any() else 1.
        dd.update(surrogate_floor=.25+.75*g,surrogate_sqrt=np.sqrt(g),surrogate_sq=g*g,surrogate_cube=g*g*g,
                  surrogate_global=np.full(g.shape,avg,np.float32),surrogate_coherence=g*dd['coherence'],surrogate_consensus=g*dd['consensus'])

if __name__=='__main__':main()
