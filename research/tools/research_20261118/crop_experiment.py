"""Paired inference for field of view, resampling, and scale drift."""
from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from protocol import ROOT, dev_core, document, event, mean_by
from nyu_experiments import panel

WIDTH, HEIGHT = 640, 480


def crop_box(factor, position):
    width, height = int(WIDTH*factor), int(HEIGHT*factor)
    if position == 'center':
        x, y = (WIDTH-width)//2, (HEIGHT-height)//2
    else:
        x, y = int((WIDTH-width)*.73), int((HEIGHT-height)*.23)
    return x, y, width, height


def views(rgb, box):
    x, y, w, h = box
    patch = rgb[y:y+h, x:x+w]
    resized_crop = cv2.resize(patch, (WIDTH,HEIGHT), interpolation=cv2.INTER_CUBIC)
    lowres = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_AREA)
    full_resampled = cv2.resize(lowres, (WIDTH,HEIGHT), interpolation=cv2.INTER_CUBIC)
    reflect = cv2.copyMakeBorder(patch, y, HEIGHT-y-h, x, WIDTH-x-w, cv2.BORDER_REFLECT_101)
    median = np.ones_like(rgb) * np.median(patch.reshape(-1,3),axis=0).astype(np.uint8)
    median[y:y+h,x:x+w] = patch
    return resized_crop, full_resampled, reflect, median


def log_edges(depth):
    label = np.log(np.maximum(depth, .001)).astype(np.float32)
    dx = cv2.Sobel(label, cv2.CV_32F, 1, 0, scale=1/8)
    dy = cv2.Sobel(label, cv2.CV_32F, 0, 1, scale=1/8)
    return np.hypot(dx, dy) > .047


def edge_score(pred, gt, mask):
    safe = cv2.erode(mask.astype(np.uint8), np.ones((5,5),np.uint8)) > 0
    a = log_edges(pred) & safe
    b = log_edges(gt) & safe
    se = np.ones((5,5),np.uint8)
    n_a, n_b = int(a.sum()), int(b.sum())
    precision = float((a & (cv2.dilate(b.astype(np.uint8),se)>0)).sum()/n_a) if n_a else 0.
    recall = float((b & (cv2.dilate(a.astype(np.uint8),se)>0)).sum()/n_b) if n_b else None
    f_score = None if recall is None else (2*precision*recall/(precision+recall) if precision+recall else 0.)
    return f_score, n_b


def scores(estimate, baseline, truth, mask):
    p, b, g = estimate[mask], baseline[mask], truth[mask]
    rel = np.abs(p-g)/g
    log_ratio = np.log(np.maximum(p,.001)/np.maximum(b,.001))
    f_score, true_edges = edge_score(estimate, truth, mask)
    return dict(pixels=int(mask.sum()), AbsRel=float(rel.mean()), drift=float(np.median(p-b)),
                abs_drift=float(np.median(np.abs(p-b))), median_ratio=float(np.exp(np.median(log_ratio))),
                log_shape_change=float(np.median(np.abs(log_ratio-np.median(log_ratio)))),
                edge_f1=f_score, gt_edge_pixels=true_edges)


def confidence_interval(deltas, seed=32011118):
    rng = np.random.default_rng(seed)
    v = np.asarray(deltas)
    boot = v[rng.integers(0,len(v),(3000,len(v)))].mean(axis=1)
    return [float(np.quantile(boot,.025)), float(np.quantile(boot,.975))]


def summarize(rows):
    metrics = ['AbsRel','abs_drift','drift','median_ratio','log_shape_change','edge_f1','infer_ms']
    summary = mean_by(rows,'treatment',metrics)
    pairs = {}
    for row in rows:
        pairs.setdefault((row['id'],row['factor'],row['position']),{})[row['treatment']] = row
    for name, block in summary.items():
        if name == 'original':
            continue
        by_id = {}
        by_edge = {}
        for (image_id, _, _), variants in pairs.items():
            if name not in variants:
                continue
            candidate, original = variants[name], variants['original']
            by_id.setdefault(image_id, []).append(candidate['AbsRel']-original['AbsRel'])
            if candidate['edge_f1'] is not None and original['edge_f1'] is not None:
                by_edge.setdefault(image_id,[]).append(candidate['edge_f1']-original['edge_f1'])
        deltas = np.array([np.mean(s) for s in by_id.values()])
        block['scene_delta_AbsRel'] = float(deltas.mean())
        block['scene_bootstrap95_delta_AbsRel'] = confidence_interval(deltas)
        block['scene_edge_f1_delta'] = float(np.mean([np.mean(s) for s in by_edge.values()])) if by_edge else None
        block['scenes_better_AbsRel'] = int((deltas<0).sum())
    return summary


def run_cases(path, prepared, sample_key):
    import sys
    import torch

    torch.set_num_threads(2)
    repository = ROOT/'sources/repositories/unidepth'
    sys.path.insert(0,str(repository))
    from unidepth.models import UniDepthV2

    device = torch.device('cuda')
    checkpoint = ROOT/'sources/checkpoints/unidepth-v2-vits14'
    model = UniDepthV2.from_pretrained(str(checkpoint)).to(device).eval()
    ids = document(prepared/'samples.json')[sample_key]

    def infer(rgb):
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            result = model.infer(tensor)['depth'].squeeze().cpu().numpy().astype(np.float32)
        torch.cuda.synchronize()
        elapsed = 1000*(perf_counter()-start)
        if result.shape != (HEIGHT,WIDTH) or not np.isfinite(result).all():
            raise ValueError(f'Unexpected depth output shape/values {result.shape}')
        return np.maximum(result,.001), elapsed

    identity = np.arange(HEIGHT*WIDTH,dtype=np.float64).reshape(HEIGHT,WIDTH)
    assert np.array_equal(cv2.resize(identity,(WIDTH,HEIGHT)),identity)
    _,_,w,h = crop_box(.55,'offset')
    known = np.broadcast_to(np.arange(w,dtype=np.float32),(h,w))
    returned = cv2.resize(cv2.resize(known,(WIDTH,HEIGHT)),(w,h))
    coordinate_error = float(np.abs(known[2:-2,2:-2]-returned[2:-2,2:-2]).max())
    assert coordinate_error < 3.1e-5
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for step, (image_id,rgb,gt,cache) in enumerate(dev_core.nyu_rows(ids,rgb=True)):
        base, base_ms = infer(rgb)
        if step == 0:
            warmed, base_ms = infer(rgb)
            assert np.allclose(base,warmed,rtol=1e-5,atol=1e-5)
        full_ok = np.zeros(gt.shape,bool)
        full_ok[45:471,41:601] = dev_core.valid_gt(gt[45:471,41:601])
        for factor in (.75,.55):
            for position in ('center','offset'):
                box = crop_box(factor,position)
                x,y,w,h = box
                region = np.s_[y:y+h,x:x+w]
                crop_rgb, full, reflect, median = views(rgb,box)
                crop_depth, crop_ms = infer(crop_rgb)
                collected = {
                    'original': (base[region],base_ms),
                    'zoom_cached_prediction': (
                        cv2.resize(cv2.resize(base[region],(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR),(w,h)),0.),
                    'crop': (cv2.resize(crop_depth,(w,h),interpolation=cv2.INTER_LINEAR),crop_ms),
                }
                for name,image in [('same_view_resampled',full),('context_reflect',reflect),('context_median',median)]:
                    depth, ms = infer(image)
                    collected[name] = depth[region], ms
                mask = full_ok[region].copy()
                mask[:14] = mask[-14:] = False
                mask[:,:14] = mask[:,-14:] = False
                # No reference data chooses the anchor.
                interior = np.zeros_like(mask)
                interior[14:-14,14:-14] = True
                anchor = (~log_edges(base[region])) & interior
                if not anchor.any():
                    anchor = interior
                ratio = float(np.median(base[region][anchor]/collected['crop'][0][anchor]))
                collected['crop_anchored'] = collected['crop'][0]*ratio,crop_ms
                for name,(value, elapsed) in collected.items():
                    rows.append(dict(id=image_id,factor=factor,position=position,treatment=name,
                                     infer_ms=elapsed,anchor_multiplier=ratio if name=='crop_anchored' else None,
                                     **scores(value,base[region],gt[region],mask)))
                if step < 2 and factor == .55 and position=='offset':
                    difference = collected['crop'][0]-base[region]
                    maximum = max(float(np.quantile(np.abs(difference),.95)),.02)
                    color = cv2.applyColorMap(np.clip((difference/maximum+1)*127.5,0,255).astype(np.uint8),
                                              cv2.COLORMAP_TURBO)[:,:,::-1]
                    panel(path/f'crop_id{image_id:04}.png',
                          [rgb[region],color],['Same RGB window','Crop-depth minus full-depth'])
                    np.savez_compressed(path/f'crop_id{image_id:04}.npz',box=box,gt=gt[region],
                                        full=base[region],crop=collected['crop'][0],
                                        anchored=collected['crop_anchored'][0])
        if step % 5 == 0:
            event('crop_pairs', done=step+1,total=len(ids),image_id=image_id)
        if step == 0:
            cache_delta = float(np.mean(np.abs(base-cache)))
    dev_core.csvout(path/'per_comparison.csv',rows)
    return dict(images=len(ids),comparisons=len(rows),geometry_roundtrip_max_px=coordinate_error,
                full_inference_first_image_mean_vs_cache_m=cache_delta,summary=summarize(rows),
                gpu_peak_MiB=torch.cuda.max_memory_allocated()/1048576,
                mode='RGB-only fixed model. Masked-region metrics are supplementary, not official full-image scores.',
                crop_factors=[.75,.55], context_controls=['reflect','median'])


def first_pass(path, prepared):
    return run_cases(path, prepared, 'crop_initial')


def expanded(path, prepared):
    return run_cases(path, prepared, 'crop_expansion')
