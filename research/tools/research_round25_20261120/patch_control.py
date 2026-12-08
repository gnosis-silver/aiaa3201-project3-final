"""Attribute a same-mask layer patch to routing, visible RGB, and newly seen color."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np

from run import (HERE, MAIN, OUT, PROJECT, all_views, fingerprints, load, mean, rgb_error, top_mask)
from run import core, real_examples, synthetic_inputs
from assets import sha, write_json
from fusion import MIN_CHANGE, MIN_EXPOSURE
from research_round22_20261120.run import save_csv


def inspect(example, show=False):
    maps, backs, props = all_views(example)
    rows, preview = [], {}
    valid = example.regions['valid']
    for focus,references in example.refs.items():
        base, layers, fields = core(example,focus,props,backs)
        masks = example.regions
        for pair,a,b in example.pairs:
            keys = [(pair,s.name) for s in (a,b)]
            deltas = [np.clip(base+layers[k]-layers['center'],0.,1.) for k in keys]
            ready = [valid & (fields[k+('v',)]>=MIN_EXPOSURE)&(rgb_error(base,img)>=MIN_CHANGE)
                     for k,img in zip(keys,deltas)]
            count = int(np.floor(MAIN*min(m.sum() for m in ready)+.5))
            for key, delta_image, selected in zip(keys,deltas,ready):
                mask = top_mask(fields[key+('vr',)],selected,count)
                outputs = {'continuous':base,'side_delta':delta_image,'center_patch':layers['center'],
                           'withheld_patch':layers[key+('withheld',)],'side_patch':layers[key]}
                for target,reference in references.items():
                    origin = rgb_error(base,reference)
                    for version,img in outputs.items():
                        output = np.where(mask[...,None],img,base)
                        error = rgb_error(output,reference)
                        change = error-origin
                        for region,selection in masks.items():
                            if not selection.any():
                                continue
                            rows.append(dict(case=example.case,kind=example.kind,focus=focus,pair=pair,side=key[1],
                                             reference=target,region=region,variant=version,written=count,mae_pp=100*mean(error,selection),
                                             gain_pp=-100*mean(change,selection),damage=mean(change>=.01,selection)))
                        if show and pair=='50-54' and key[1]=='54' and target=='full':
                            preview[f'{focus}__{version}'] = output
                if show and pair=='50-54' and key[1]=='54':
                    preview[f'{focus}__write'] = mask
    return rows, preview


def simulate(spec,config):
    cv2.setNumThreads(1)
    _, pressure = synthetic_inputs(spec,config)
    return inspect(replace(pressure,pairs=pressure.pairs[:1]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    folder = OUT/f'local-{args.attempt:03}'
    token = f'{args.attempt:03}'
    record_path = OUT/f'attribution-{token}.json'
    assert not record_path.exists()
    main_record = load(folder/'run.json')
    assert main_record['status']=='completed'
    for name in ('input_sha256','source_sha256','output_sha256'):
        assert all(sha(PROJECT/k)==v for k,v in main_record[name].items())
    paths = [folder/'run.json',HERE/'PATCH_PROTOCOL.md',Path(__file__)]
    rec = dict(status='frozen',inputs=fingerprints(paths))
    write_json(record_path,rec)
    config=load(folder/'roster.json')
    layouts=[s for s in config['layouts'] if not s['plane']]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[row for batch in pool.map(simulate,layouts,repeat(config)) for row in batch]
    for case in real_examples():
        real,view=inspect(replace(case,pairs=case.pairs[:3]),show=case.kind=='real')
        rows.extend(real)
        if view:
            arrays=OUT/f'attribution-{token}.npz'
            np.savez_compressed(arrays,**view)
    table=OUT/f'attribution-{token}.csv'
    save_csv(table,rows)
    rec.update(status='completed',rows=len(rows),outputs=fingerprints([table,arrays]))
    write_json(record_path,rec)
    print(f'{len(rows)} matched-mask scores',flush=True)


if __name__=='__main__':
    main()
