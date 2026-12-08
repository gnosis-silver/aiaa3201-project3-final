"""Check method ranking and hidden-color ambiguity on one dense aperture crop."""
import argparse
from pathlib import Path

import numpy as np

from optics import FOCUSES
from run import METHODS, OUT, SHOW, check_run, dev_core, doc, fingerprints, folder_for
from verify import dense_disk, grid, refocus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', default=1, type=int)
    args = parser.parse_args()
    folder = folder_for(args.attempt)
    check_run(folder)
    spec, = [r for r in doc(folder / 'roster.json')['layouts'] if r['case'] == SHOW]
    window = (43, 19, 79, 47)
    x0, y0, x1, y1 = window
    crop = np.s_[y0:y1, x0:x1]
    dense = grid(spec, 8, window)
    disk = dense_disk()
    results = []
    base_path = folder / 'main_example.npz'
    hidden_path = folder / 'hidden_example.npz'
    with np.load(base_path, allow_pickle=False) as methods, np.load(hidden_path, allow_pickle=False) as hidden:
        for mode, (front, back) in FOCUSES.items():
            exact = refocus(dense, disk, front, back)
            a, b = [refocus(dense, disk, front, back, name) for name in ('green', 'violet')]
            reference = methods[f'{mode}_reference'][crop]
            for region in ('mixed', 'edge_band', 'background_edge'):
                selected = methods[f'mask_{region}'][crop]
                nominal_gap = abs(hidden[f'{mode}_green'][crop] - hidden[f'{mode}_violet'][crop])
                estimates = {name: float(100*np.mean(abs(methods[f'{mode}_{name}'][crop][selected]-exact[selected])))
                             for name in METHODS}
                results.append(dict(focus=mode, region=region, pixels=int(selected.sum()),
                                    reference_difference_pct=float(100*np.mean(abs(reference[selected]-exact[selected]))),
                                    methods_vs_dense_pct=estimates,
                                    nominal_hidden_reference_difference_pct=float(100*np.mean(nominal_gap[selected])),
                                    dense_hidden_reference_difference_pct=float(100*np.mean(abs(a[selected]-b[selected])))))
        print('Dense reference and hidden colors checked on 36 × 28 crop.', flush=True)
    artifact = OUT / f'dense-crop-{args.attempt:03}.json'
    dev_core.dump(artifact, dict(status='completed', run=folder.name, case=SHOW, window=window,
                  aperture_points=len(disk), supersample=8, rows=results,
                  inputs=fingerprints([folder/'run.json', base_path, hidden_path, Path(__file__).resolve(),
                                       Path(__file__).with_name('verify.py')])))


if __name__ == '__main__':
    main()
