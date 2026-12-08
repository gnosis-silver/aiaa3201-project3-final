"""Replay the project's existing protected Gaussian blur on the frozen near-focus scenes."""
import argparse
from pathlib import Path
import sys

import numpy as np

from optics import Scene, known_depth_and_regions, ray_image
from run import ROOT, check_run, dev_core, doc, fingerprints, folder_for, luma_std, plain_scores

TOOLS = ROOT / 'tools/part3_development'
sys.path.append(str(TOOLS))
from focus_blur import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    run = folder_for(args.attempt)
    check_run(run)
    config = doc(run / 'roster.json')
    result = run.parent / f"project-renderer-{args.attempt:03}"
    result.mkdir()
    aperture = np.array(config['lens'])
    rows = []
    for spec in config['layouts']:
        scene = Scene(spec)
        pinhole = scene.center_image()
        hard, alpha, regions = known_depth_and_regions(scene)
        depth = np.where(hard, 1.5, 3.)
        # A uniform disk of radius 5 has one-axis standard deviation 2.5.
        output = render(pinhole, depth, 1.5, 2.5)
        reference, _ = ray_image(scene, 0, -5, aperture)
        texture = (alpha == 0) & ~regions['edge_band']
        texture[:7] = texture[-7:] = texture[:, :9] = texture[:, -9:] = False
        ratio = luma_std(output, texture) / luma_std(pinhole, texture)
        for key, error in plain_scores(output, reference, regions).items():
            rows.append(dict(case=spec['case'], region=key, mae_pct=error, luma_std_ratio=ratio))
        if spec['case'] == config['hidden_cases'][1]:
            np.savez_compressed(result / 'example.npz', protected_gaussian=output, reference=reference)
    output = result / 'scores.csv'
    dev_core.csvout(output, rows)
    summary = {region: float(np.mean([row['mae_pct'] for row in rows if row['region'] == region]))
               for region in ('mixed', 'edge_band', 'background_edge')}
    dev_core.dump(result / 'result.json', dict(status='completed', source_run=run.name, cases=len(config['layouts']),
                  mean_mae_pct=summary, far_texture_luma_std_ratio=float(np.mean([row['luma_std_ratio'] for row in rows])),
                  operation='focus_blur.render default configuration, near focus, hard measured depth, Gaussian sigma 2.5',
                  input_and_output_sha256=fingerprints([run/'run.json', TOOLS/'focus_blur.py', Path(__file__).resolve(), output,
                                                        result/'example.npz'])))
    print(summary)


if __name__ == '__main__':
    main()
