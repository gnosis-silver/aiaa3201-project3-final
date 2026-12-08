"""Separate mechanism classes to expose selection variance and localization effect."""
from core import *
from stereo_runtime import FIELDS,usable,apply_prepared,add_refined_gates
from stereo_develop import family,metric
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stereo-004');args=ap.parse_args()
    src=OUT/'stereo-003';candidates=json.loads((src/'candidate_specs.json').read_text());a=np.load(src/'selection_losses.npz');loss=a['losses'];amp=a['ampgrid'];scenes=a['scenes'].tolist();fam=np.array([family(s) for s in scenes]);stats=json.loads((src/'surrogate_signals.json').read_text())
    folder,meta=start(args.name,'stereo',dict(source='stereo003 samples32768',purpose='compare fixed gate mechanisms under identical selection and evaluate family influence',
        main_fields=['gaussian40','heat10000'],original_valid_unchanged=True))
    try:
        base=[i for i,c in enumerate(candidates) if c['self_mix']==0 and c['field'] in ['gaussian40','heat10000']]
        pools={g:[i for i in base if candidates[i]['gate']==g] for g in sorted({candidates[i]['gate'] for i in base})}
        pools['fullfield_strong']=[i for i,c in enumerate(candidates) if c['self_mix']==0 and c['gate']=='surrogate_strong']
        pools['fixed_gaussian_strong']=[i for i,c in enumerate(candidates) if c['self_mix']==0 and c['gate']=='surrogate_strong' and c['field']=='gaussian40']
        def fit(train,indices):
            m=loss[train].mean(0)[indices];ci,ai=np.unravel_index(np.argmin(m),m.shape);return indices[ci],ai
        def choose(train,indices):
            values={j:[] for j in indices}
            for inner in sorted(set(fam[train])):
                tr=train&(fam!=inner);val=train&(fam==inner)
                for j in indices:
                    ci,ai=fit(tr,[j]);values[j].extend(loss[val,j,ai].tolist())
            j=min(values,key=lambda z:np.mean(values[z]));return fit(train,[j])
        selected={}
        for outer in sorted(set(fam)):
            selected[outer]={}
            for k,indices in pools.items():
                ci,ai=choose(fam!=outer,indices);selected[outer][k]=dict(candidates[ci],amplitude=float(amp[ai]))
        cache=OUT/'stereo-002/cache';ds=ROOT/'sources/datasets/middlebury-pilot';rows=[]
        for s in scenes:
            with np.load(previous.PILOTS/'stereo-002/arrays'/f'{s}.npz') as inp:d=inp['sgbm']
            calib=parse_middlebury_calibration(ds/'data'/s/'calib.txt');g=read_pfm(ds/'gt'/s/'disp0GT.pfm').squeeze()
            with np.load(cache/f'{s}.npz') as inp:
                prep=dict(mono=inp['mono'],valid=usable(d,calib),fields={n:inp['field_'+n] for n in FIELDS},
                    gates={n:{k:inp['gate_'+n+'_'+k] for k in ['none','surrogate_soft','surrogate_strong','surrogate_signed','consensus','coherence','joint']} for n in FIELDS})
            add_refined_gates(prep)
            for name,c in selected[family(s)].items():
                q=apply_prepared(prep,d,calib,c['field'],c['gate'],c['amplitude']);rows.append(dict(scene=s,family=family(s),variant=name,field=c['field'],gate=c['gate'],amplitude=c['amplitude'],**metric(q,g,calib,d)))
        csvout(folder/'per_scene.csv',rows);summary={}
        old=list(csv.DictReader((OUT/'stereo-002/per_scene.csv').open()));old={r['scene']:float(r['MAE_px']) for r in old if r['variant']=='old006_exact'}
        for v in pools:
            rr=[r for r in rows if r['variant']==v];delta=np.array([r['MAE_px']-old[r['scene']] for r in rr])
            summary[v]={k:float(np.mean([r[k] for r in rr])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']}
            summary[v].update(improved_vs006=int(sum(delta<0)),worse_vs006=int(sum(delta>0)),worst_vs006=float(delta.max()),
                leave_family_out_mean_delta_range=[float(min(np.mean([r['MAE_px']-old[r['scene']] for r in rr if family(r['scene'])!=f]) for f in set(fam))),
                    float(max(np.mean([r['MAE_px']-old[r['scene']] for r in rr if family(r['scene'])!=f]) for f in set(fam)))])
        deploy={}
        for name,indices in pools.items():
            ci,ai=choose(np.ones(len(scenes),bool),indices);deploy[name]=dict(candidates[ci],amplitude=float(amp[ai]))
        dump(folder/'outer_choices.json',selected);dump(folder/'deployment_candidates.json',deploy)
        finish(folder,meta,dict(summary=summary,deployment_candidates=deploy,
            caveat='Mechanism choices repeatedly inspected development, not an independent selection test. Fixed mechanism tables retained to show whether added hyperparameter capacity actually helps.'))
        print(json.dumps(summary,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
