"""No learned-rule retuning: direction-only flip controls and audit diagnostics."""
from core import *
def main():
    m=manifest();prior=set(m['explore_ids']+m['check_ids']+m['extension_ids']);groups={m['group_by_id'][str(i)] for i in prior}
    folder,meta=start('simple-controls-001','benefit_selection',dict(
        fixed_rules=['apply harmonic flip only if farther','only if closer'],
        reason='determine if predicted benefit exceeds a simple correction-direction rule; no frozen-rule changes',
        roles='same635 and283 group-disjoint checks as frozen expansion'))
    try:
        rec={};oldmetrics={}
        with (OUT/'selection-expansion-001/benefit_rule.csv').open() as f:
            for r in csv.DictReader(f):oldmetrics[int(r['id'])]=r
        all_aux=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(m['development_ids'],False)):
            fl=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['flip'] if idx in prior else np.load(OLD/'local-full-001/flips'/f'{idx:04d}.npy')
            q=2/(1/p+1/fl);role='prior160' if idx in prior else ('disjoint_group' if m['group_by_id'][str(idx)] not in groups else 'additional_same_group')
            t=crop(g);v=mask(t);be=np.abs(np.clip(crop(p),.001,10)-t)/np.maximum(t,.001);qe=np.abs(np.clip(crop(q),.001,10)-t)/np.maximum(t,.001)
            for name,accept in [('farther',q>p),('closer',q<p)]:
                z=np.where(accept,q,p);rr=dict(id=idx,role=role,**metrics(z,g))
                cov=float(np.mean(crop(accept)[v]));rr['acceptance_fraction']=cov
                rr['same_area_random_expected_AbsRel']=float(np.mean(be[v]+cov*(qe[v]-be[v])))
                rec.setdefault(name,[]).append(rr)
            all_aux.append(dict(id=idx,role=role,oracle_AbsRel=float(np.mean(np.minimum(be[v],qe[v]))),beneficial_fraction=float(np.mean(be[v]>qe[v]))))
            if n%200==0:print(json.dumps(dict(done=n+1)),flush=True)
        summary={}
        for name,rr in rec.items():
            summary[name]={}
            for role in ['all795','prior160','additional635','disjoint_group']:
                rs=[r for r in rr if role=='all795' or (role=='additional635' and r['role']!='prior160') or r['role']==role]
                sm=aggregate(rs)
                for k in ['acceptance_fraction','same_area_random_expected_AbsRel']:sm[k]=float(np.mean([r[k] for r in rs]))
                summary[name][role]=sm
            csvout(folder/(name+'.csv'),rr)
        csvout(folder/'oracle.csv',all_aux)
        finish(folder,meta,dict(summary=summary,oracle_diagnostic_only=True))
        print(json.dumps({k:{role:s['AbsRel'] for role,s in v.items()} for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
