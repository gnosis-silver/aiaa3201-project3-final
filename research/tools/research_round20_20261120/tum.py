"""Read TUM archive timestamps, derive pose-only windows, and keep selected images."""
from bisect import bisect_left
import gzip
from pathlib import PurePosixPath
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from acquire import archive_path

FRAMES = 32
POSE_CHECKPOINTS = (0, 16, 31)
META = {'rgb.txt', 'depth.txt', 'groundtruth.txt'}


def metadata(name):
    prefix = 'rgbd_dataset_' + name
    paths = {f'{prefix}/{p}' for p in META}
    result = {}
    with tarfile.open(archive_path(name), 'r|gz') as tar:
        for member in tar:
            if member.name in paths:
                assert member.isfile() and member.size < 8 * 1024**2
                filename = PurePosixPath(member.name).name
                assert filename not in result
                result[filename] = tar.extractfile(member).read()
                if len(result) == len(META):
                    break
    assert set(result) == META, (name, result.keys())
    return result


def entries(raw):
    return [line.split() for line in raw.decode('utf-8').splitlines() if line.strip() and not line.lstrip().startswith('#')]


def associations(raw):
    result = sorted((float(t), str(PurePosixPath(path))) for t, path in entries(raw))
    assert all(a[0] < b[0] for a, b in zip(result[:-1], result[1:], strict=True))
    return result


def closest(values, t):
    k = bisect_left(values, t)
    return min((i for i in (k - 1, k) if 0 <= i < len(values)), key=lambda i: abs(values[i] - t))


def match_input(rgb, depth, groundtruth):
    t_rgb = [r[0] for r in rgb]
    gt = np.array(entries(groundtruth), dtype=float)
    order = np.argsort(gt[:, 0], kind='stable')
    gt = gt[order]
    assert np.all(np.diff(gt[:, 0]) > 0) and np.all(np.isfinite(gt))
    k = np.searchsorted(gt[:, 0], t_rgb, side='right')
    valid = (k > 0) & (k < len(gt))
    k = np.clip(k, 1, len(gt) - 1)
    valid &= (gt[k, 0] - gt[k - 1, 0]) <= .035
    positions = np.full((len(rgb), 3), np.nan)
    poses = np.full((len(rgb), 3, 3), np.nan)
    t_valid = np.array(t_rgb)[valid]
    positions[valid] = np.column_stack([np.interp(t_valid, gt[:, 0], gt[:, j]) for j in (1, 2, 3)])
    poses[valid] = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(t_valid).as_matrix()

    stamps = [r[0] for r in depth]
    matched = []
    for t in t_rgb:
        idx = closest(stamps, t)
        matched.append(depth[idx] if abs(stamps[idx] - t) <= .022 else None)
    return np.array(t_rgb), positions, poses, valid, matched


def candidate_windows(rgb, depth, groundtruth):
    stamps, positions, poses, valid, matched = match_input(rgb, depth, groundtruth)
    windows = []
    for i in range(len(rgb) - FRAMES + 1):
        end = i + FRAMES
        s = slice(i, end)
        if not valid[s].all() or matched[i] is None or matched[end - 1] is None:
            continue
        interval = stamps[s] - stamps[i]
        if not .86 <= interval[-1] <= 1.25 or np.diff(interval).max() > .075:
            continue
        path = (positions[s] - positions[i]) @ poses[i]
        rot = poses[i].T @ poses[s]
        angles = Rotation.from_matrix(rot).magnitude() * 180 / np.pi
        lateral = np.linalg.norm(path[:, :2], axis=1)
        z = float(path[-1, 2])
        advances = z >= .07 and .08 * z <= path[16, 2] <= .92 * z and path[:, 2].min() >= -.035
        geometric = advances and lateral[-1] <= z and lateral.max() <= .30 and angles.max() <= 22
        axial = geometric and lateral[-1] <= .65 * z and lateral.max() <= .16 and angles.max() <= 18
        turning = abs(z) <= .045 and lateral.max() <= .14 and 3 <= angles.max() <= 19
        if not (geometric or turning):
            continue
        windows.append(dict(start_index=i, end_index=end - 1, kind='push' if geometric else 'rotation',
                            category='forward_dominant' if axial else 'forward_mixed' if geometric else 'rotation',
                            axial_m=z, lateral_m=float(lateral[-1]), max_lateral_m=float(lateral.max()),
                            end_rotation_deg=float(angles[-1]), max_rotation_deg=float(angles.max()),
                            duration_s=float(interval[-1]), axial_path_m=path[:, 2].tolist(),
                            frames=[dict(rgb_time=rgb[j][0], rgb_file=rgb[j][1], pos_world_m=positions[j].tolist(),
                                         camera_to_world=poses[j].tolist()) for j in range(i, end)],
                            depths=[dict(index=k, time=matched[i + k][0], file=matched[i + k][1])
                                    for k in POSE_CHECKPOINTS if matched[i + k] is not None]))
    return windows


def freeze_windows(name, files):
    rgb = associations(files['rgb.txt'])
    depth = associations(files['depth.txt'])
    candidates = candidate_windows(rgb, depth, files['groundtruth.txt'])
    selected = []
    for kind, count, field in (('push', 6, 'axial_m'), ('rotation', 3, 'max_rotation_deg')):
        ordered = sorted((w for w in candidates if w['kind'] == kind),
                         key=lambda w: (w['category'] == 'forward_mixed', -w[field], w['start_index']))
        chosen = 0
        for window in ordered:
            if any(a['start_index'] <= window['end_index'] and a['end_index'] >= window['start_index'] for a in selected):
                continue
            selected.append(dict(sequence=name, clip=f'{name}-{kind}-{chosen + 1:02}', **window))
            chosen += 1
            if chosen == count:
                break
    counts = {kind: dict(candidates=sum(w['kind'] == kind for w in candidates),
                         selected=sum(w['kind'] == kind for w in selected)) for kind in ('push', 'rotation')}
    return selected, dict(rgb_frames=len(rgb), depth_frames=len(depth), **counts)


def retain_members(name, target, plan):
    if not plan:
        return 0
    prefix = 'rgbd_dataset_' + name
    names = {frame['rgb_file'] for clip in plan for frame in clip['frames']}
    names |= {depth['file'] for clip in plan for depth in clip['depths']}
    for path in names:
        parsed = PurePosixPath(path)
        assert len(parsed.parts) == 2 and parsed.parts[0] in ('rgb', 'depth') and parsed.suffix == '.png'
        assert '..' not in parsed.parts and not parsed.is_absolute()
    numbers = len(names)
    paths = {f'{prefix}/{path}': target / path for path in names}
    with gzip.open(archive_path(name), 'rb') as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                if member.name in paths:
                    assert member.isfile() and 0 < member.size < 8 * 1024**2
                    file = paths.pop(member.name)
                    file.parent.mkdir(parents=True, exist_ok=True)
                    content = tar.extractfile(member).read()
                    assert len(content) == member.size and content[:8] == b'\x89PNG\r\n\x1a\n'
                    file.write_bytes(content)
        # Continue through the gzip trailer so its integrity check is also exercised.
        while stream.read(1 << 20):
            pass
    if paths:
        raise ValueError(f'Missing archived data: {list(paths)[:5]}')
    return numbers
