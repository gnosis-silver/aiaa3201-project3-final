"""Freeze motion and RGB-D track support before model scoring."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera_math import backproject, bilinear, in_camera, in_reference, inside, project
from records import HERE, PROJECT, R20, TOOLS, csv_rows, dump, load, running, stage_folder, verify_hashes, write_csv
from research_round20_20261120.measure import camera_for

CHECKPOINTS = (0, 16, 31)


def open_images(clip, folder, selected):
    k, maps = camera_for(clip['sequence'])
    base = folder / 'native_inputs' / clip['sequence']
    rgb, depth = [], []
    for index in selected:
        path = base / clip['frames'][index]['rgb_file']
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert original is not None and original.shape == (480, 640, 3)
        rgb.append(cv2.remap(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), *maps, cv2.INTER_LINEAR))
        path = base / next(row['file'] for row in clip['depths'] if row['index'] == index)
        original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert original is not None and original.dtype == np.uint16 and original.shape == (480, 640)
        depth.append(cv2.remap(original, *maps, cv2.INTER_NEAREST).astype(np.float64) / 5000.)
    return np.stack(rgb), np.stack(depth), k


def texture_support(depth, uv):
    ok = inside(uv, depth.shape[1], depth.shape[0], 4.)
    centers = np.rint(uv[ok]).astype(int)
    x = centers[:, 0, None, None] + np.arange(-1, 2)[None, None, :]
    y = centers[:, 1, None, None] + np.arange(-1, 2)[None, :, None]
    patch = depth[y, x].reshape(-1, 9)
    med = np.median(patch, axis=1)
    eligible = ((patch >= .45) & (patch <= 6.)).all(axis=1)
    eligible &= np.ptp(patch, axis=1) <= np.maximum(.055, med * .04)
    ok[np.flatnonzero(ok)] = eligible
    values = np.zeros(len(uv), dtype=float)
    values[ok] = bilinear(depth, uv[ok])
    return ok, values


def evaluate_tracks(uv0, uv1, depth0, depth1, k, rotation, center):
    valid0, z0 = texture_support(depth0, uv0)
    valid1, z1 = texture_support(depth1, uv1)
    ref0 = backproject(uv0, z0, k)
    ref1 = backproject(uv1, z1, k)
    to1 = in_camera(ref0, rotation, center)
    to0 = in_reference(ref1, rotation, center)
    eligible = valid0 & valid1 & (to1[:, 2] > .25) & (to0[:, 2] > .25)
    residual = np.full((len(uv0), 2), np.inf)
    residual[eligible, 0] = np.linalg.norm(project(to1[eligible], k) - uv1[eligible], axis=1)
    residual[eligible, 1] = np.linalg.norm(project(to0[eligible], k) - uv0[eligible], axis=1)
    forward = np.abs(to1[:, 2] - z1) <= np.maximum(.05, .035 * z1)
    backward = np.abs(to0[:, 2] - z0) <= np.maximum(.05, .035 * z0)
    geometry_ok = eligible & forward & backward
    support = geometry_ok & (residual <= 2.).all(axis=1)
    strict = geometry_ok & (residual <= 1.).all(axis=1)
    return dict(z0=z0, z1=z1, pixels=residual, valid_depth=valid0 & valid1,
                full_support=support, strict_support=strict)


def freeze_clip(clip, frozen, track_rows):
    selected = [row['index'] for row in clip['depths']]
    assert selected[0] == 0 and all(index in CHECKPOINTS for index in selected)
    rgb, depth, k = open_images(clip, frozen, selected)
    ids = np.array([int(row['track']) for row in track_rows])
    assert len(np.unique(ids)) == len(ids)
    xy = np.float64([[[float(row[f'u{index}']), float(row[f'v{index}'])]
                       for row in track_rows] for index in selected]).reshape(len(selected), -1, 2)
    frames = [clip['frames'][index] for index in selected]
    first = np.array(frames[0]['camera_to_world'])
    poses = np.array([frame['camera_to_world'] for frame in frames])
    translations = np.array([frame['pos_world_m'] for frame in frames])
    rotations = first.T @ poses
    centers = (translations - translations[0]) @ first
    metadata, evidence = [], []
    arrays = dict(rgb=rgb, registered_depth=depth.astype(np.float32), xy=xy, intrinsics=np.repeat(k[None, ...], len(rgb), axis=0),
                  rotations=rotations, centers=centers, ids=ids)
    for j, index in enumerate(selected[1:], 1):
        angle = float(np.degrees(Rotation.from_matrix(rotations[j]).magnitude()))
        translation = float(np.linalg.norm(centers[j]))
        match = evaluate_tracks(xy[0], xy[j], depth[0], depth[j], k, rotations[j], centers[j])
        sync = [abs(f['rgb_time'] - d['time']) for f, d in zip((frames[0], frames[j]),
                (clip['depths'][0], clip['depths'][j]), strict=True)]
        metadata.append(dict(clip=clip['clip'], sequence=clip['sequence'], endpoint=index, view=j,
                             angle_deg=angle, translation_m=translation, rgb_depth_skew_ms=1000. * max(sync),
                             candidate_tracks=len(ids), valid_depth=int(match['valid_depth'].sum()),
                             tracks=int(match['full_support'].sum()), strict=int(match['strict_support'].sum())))
        for i, track_id in enumerate(ids):
            p, q = match['pixels'][i]
            evidence.append(dict(clip=clip['clip'], endpoint=index, track=int(track_id),
                                 u0=xy[0, i, 0], v0=xy[0, i, 1], u1=xy[j, i, 0], v1=xy[j, i, 1],
                                 z0=match['z0'][i], z1=match['z1'][i], lr_px=float(p) if np.isfinite(p) else None,
                                 rl_px=float(q) if np.isfinite(q) else None, accepted=bool(match['full_support'][i]),
                                 strict=bool(match['strict_support'][i])))
        arrays.update({f'{key}_{j}': value for key, value in match.items()})
    return arrays, metadata, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frozen = R20 / 'freeze-001'
    track_folder = R20 / 'score-001'
    roster = frozen / 'pose_roster.json'
    tracks = track_folder / 'tracks.csv'
    parents = [load(path / 'run.json') for path in (frozen, track_folder)]
    assert all(record['status'] == 'completed' for record in parents)
    clips = [clip for clip in load(roster) if clip['kind'] == 'rotation']
    assert len(clips) == 10 and len({row['clip'] for row in clips}) == 10
    files = []
    for clip in clips:
        native = frozen / 'native_inputs' / clip['sequence']
        files.extend(native / row['file'] for row in clip['depths'])
        files.extend(native / clip['frames'][row['index']]['rgb_file'] for row in clip['depths'])
    bindings = {}
    for parent in parents:
        bindings.update(parent['output_sha256'])
    verify_hashes({file.relative_to(PROJECT).as_posix(): bindings[file.relative_to(PROJECT).as_posix()]
                   for file in [roster, tracks, *files]})
    inputs = [roster, tracks, frozen / 'run.json', track_folder / 'run.json', *files]
    observed = csv_rows(tracks)
    out = stage_folder('capture', args.attempt)
    sources = [Path(__file__), HERE / 'camera_math.py', TOOLS / 'research_round20_20261120/measure.py',
               TOOLS / 'research_round19_20261120/motion_fit.py']
    with running(out, sources, inputs, dict(images=CHECKPOINTS, max_px=2., strict_px=1., minimum_count=8)):
        meta, evidence = [], []
        for clip in clips:
            data = [row for row in observed if row['clip'] == clip['clip'] and row['variant'] == 'real_rotation']
            output, rows, support = freeze_clip(clip, frozen, data)
            np.savez_compressed(out / f"{clip['clip']}.npz", **output)
            meta.extend(rows)
            evidence.extend(support)
            print(clip['clip'], [(r['tracks'], r['strict']) for r in rows], flush=True)
        assert len(meta) == 20
        dump(out / 'pairs.json', meta)
        write_csv(out / 'support.csv', evidence)


if __name__ == '__main__':
    main()
