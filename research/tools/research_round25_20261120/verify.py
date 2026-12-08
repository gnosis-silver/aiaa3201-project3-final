"""Verify equal write counts, image reconstruction and matched-mask attribution."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from run import OUT, PROJECT, load, sha, write_json
from datasets import synthetic_inputs
from fusion import METHODS


def rows(path):
    with path.open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def close(a,b,tol=4.e-6):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.)


def score(image,target,mask):
    return float(100*np.abs(image[mask].astype(np.float64)-target[mask]).sum()/(3*mask.sum()))


def keyed(table,keys):
    found = {tuple(row[k] for k in keys):row for row in table}
    assert len(found)==len(table)
    return found


def validate_main(folder):
    run = load(folder/'run.json')
    assert run['status']=='completed'
    for source in ('input_sha256','source_sha256','output_sha256'):
        for key,digest in run[source].items():
            assert sha(PROJECT/key)==digest,key
    for key,digest in run['source_sha256'].items():
        assert sha(folder/'source_snapshot'/key)==digest,key
    config = load(folder/'roster.json')
    assert len(config['layouts'])==60 and sum('screen' in s for s in config['layouts'])==12
    assert [v['case'] for v in config['layouts'] if 'screen' in v]==list(dict.fromkeys(v['case'] for v in config['layouts'] if 'screen' in v))
    return config


def check_counts(all_scores):
    dimensions=('case','noise','focus','pair','side','area','controls','reference','region')
    full = keyed(all_scores, (*dimensions,'method'))
    groups=defaultdict(list)
    same=defaultdict(list)
    oracle_groups=defaultdict(list)
    for r in all_scores:
        if r['controls']!='delta':
            continue
        groups[tuple(r[k] for k in dimensions)].append(r)
        same[tuple(r[k] for k in ('case','noise','focus','pair','area','reference','region'))].append(r)
        if r['reference']=='full':
            oracle_groups[tuple(r[k] for k in ('case','noise','focus','pair','side','area'))].append(r)
    for rs in groups.values():
        assert {r['method'] for r in rs}==set(METHODS)
        assert len({r['written'] for r in rs})==1
        for r in rs:
            expected=int(np.floor(float(r['area'])*int(r['common_pool'])+.5))
            assert int(r['written'])==expected<=int(r['candidate_count'])
            assert 0<=int(r['written_region'])<=min(int(r['written']),int(r['pixels']))
            assert (r['written_damage']=='')==(int(r['written_region'])==0)
            if r['kind'] in ('printed','real_printed') and r['method']=='local_residual' and r['area']=='0.35':
                allowed = tuple((r[k] if k!='controls' else 'withheld') for k in dimensions) + (r['method'],)
                close(float(full[allowed]['mae_pp']),float(r['mae_pp']),6.e-8)
    for rs in same.values():
        assert len({r['written'] for r in rs})==1
        assert len({r['side'] for r in rs})==2
    for rs in oracle_groups.values():
        valid=next(r for r in rs if (r['method'],r['region'])==('oracle','valid'))
        assert float(valid['mae_pp']) <= min(float(r['mae_pp']) for r in rs if r['region']=='valid')+1.e-7
    return full,len(groups)


def check_views(data):
    groups=defaultdict(dict)
    for r in data:
        group=groups[tuple(r[k] for k in ('case','noise','focus','pair'))]
        assert r['policy'] not in group
        group[r['policy']]=r
    for group in groups.values():
        assert len(group)==6
        a,b=group['first'],group['second']
        assert a['side']==b['other_side'] and a['other_side']==b['side']
        best=min(float(a['mae_pp']),float(b['mae_pp']))
        for method,key,conv in (('center_geometry','center_score',float),('two_previews','preview_score',float),
                                ('oracle_visibility','true_visible',int),('oracle_error','mae_pp',lambda v:-float(v))):
            expected=a if conv(a[key])>=conv(b[key]) else b
            assert group[method]['side']==expected['side']
        for r in group.values():
            close(float(r['mae_pp'])-best,float(r['error_regret']),1.e-12)
            close(abs(float(a['mae_pp'])-float(b['mae_pp'])),float(r['total_error_gap']),1.e-12)
    return len(groups)


def previews(folder, full):
    checks=0
    for path in sorted(folder.glob('*.npz')):
        case,noise=path.stem.rsplit('-',1)
        with np.load(path,allow_pickle=False) as p:
            names=[n for n in p.files if n.endswith('__frame')]
            for name in names:
                focus,pair,side,_=name.split('__')
                base,ref=(p[f'{focus}__{k}'] for k in ('base','ref'))
                mask=p[f'{focus}__{pair}__{side}__mask']
                props=p[f'{focus}__{pair}__{side}__exposure']
                assert props.min()>=0 and props.max()<=1.+1.e-7
                proposed=p[f'{focus}__{pair}__{side}__proposal']
                result=p[name]
                np.testing.assert_array_equal(result,np.where(mask[...,None],proposed,base))
                assert np.all(np.abs(result[mask]-base[mask]).mean(axis=1)>=.0025)
                for mode,output in (('delta',result),('withheld',p[f'{focus}__{pair}__{side}__withheld'])):
                    np.testing.assert_array_equal(output[~mask],base[~mask])
                    for region in [n[6:] for n in p.files if n.startswith('mask__')]:
                        m=p[f'mask__{region}']
                        if not m.any():
                            continue
                        row=full[case,noise,focus,pair,side,'0.35',mode,'full',region,'local_residual']
                        assert int(row['written'])==mask.sum() and int(row['written_region'])==(mask&m).sum()
                        close(score(output,ref,m),float(row['mae_pp']))
                        close(score(base,ref,m)-score(output,ref,m),float(row['gain_pp']))
                        damage=np.abs(output-ref).mean(axis=2)-np.abs(base-ref).mean(axis=2)
                        close(float((damage[m]>=.01).mean()),float(row['damage']),1.e-12)
                        checks+=1
    return checks


def attribution(out, n, folder, full):
    r=load(out/f'attribution-{n}.json')
    assert r['status']=='completed'
    for field in ('inputs','outputs'):
        for key,digest in r[field].items():
            assert sha(PROJECT/key)==digest,key
    data=rows(out/f'attribution-{n}.csv')
    assert len(data)==r['rows']
    groups=defaultdict(list)
    cross=0
    for a in data:
        key=tuple(a[k] for k in ('case','focus','pair','side','reference','region'))
        groups[key].append(a)
        variant=a['variant']
        if variant in ('side_patch','side_delta'):
            noise='mono' if a['kind'].startswith('real') else 'stress'
            mode={'side_patch':'replace','side_delta':'delta'}[variant]
            original=full[a['case'],noise,a['focus'],a['pair'],a['side'],'0.35',mode,a['reference'],a['region'],'local_residual']
            assert original['written']==a['written']
            close(float(original['mae_pp']),float(a['mae_pp']),6.e-6)
            cross+=1
    assert all(len(group)==5 and len({z['written'] for z in group})==1 for group in groups.values())
    with np.load(folder/'plants-mono.npz',allow_pickle=False) as actual, np.load(out/f'attribution-{n}.npz',allow_pickle=False) as p:
        for f in ('foreground','background'):
            np.testing.assert_array_equal(p[f'{f}__write'],actual[f'{f}__50-54__54__mask'])
            close(p[f'{f}__side_delta'],actual[f'{f}__50-54__54__frame'],2.e-7)
    return len(data),cross


def check_oracle_visibility(config, side_rows):
    spec=next(x for x in config['layouts'] if x['case']=='gate-weave-1.1-+1')
    a=next(synthetic_inputs(spec,config))
    assert a.kind=='asymmetric'
    for _,left,right in a.pairs:
        for v in (left,right):
            stored=next(r for r in side_rows if (r['case'],r['noise'],r['pair'],r['side'])==(a.case,'mild','nominal',v.name))
            assert int(stored['truly_visible'])==int(v.newly_visible.sum())
    assert not np.array_equal(a.pairs[0][1].newly_visible,a.pairs[0][2].newly_visible)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,required=True)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    n=f'{args.attempt:03}'
    folder=OUT/f'local-{n}'
    config=validate_main(folder)
    scores=rows(folder/'scores.csv')
    visibility=rows(folder/'visibility.csv')
    choices=rows(folder/'view_choice.csv')
    lookup,areas=check_counts(scores)
    checked=previews(folder,lookup)
    ncase=check_views(choices)
    check_oracle_visibility(config,visibility)
    extra,cross=attribution(OUT,n,folder,lookup)
    paths=(Path(__file__),folder/'run.json',OUT/f'attribution-{n}.json')
    write_json(OUT/f'DELIVERY_QA-{n}.json',dict(status='passed',layouts=len(config['layouts']),score_rows=len(scores),
               equal_area_groups=areas,preview_scores_recalculated=checked,view_choice_rows=len(choices),view_paired_cases=ncase,
               visibility_rows=len(visibility),attribution_rows=extra,attribution_replays=cross,
               sha256={p.relative_to(PROJECT).as_posix():sha(p) for p in paths}))
    print(f'{len(scores)} score rows, {areas} equal-area groups, {checked} saved-array checks, {cross} attribution replays.')


if __name__=='__main__':
    main()
