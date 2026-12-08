"""Planarity and card experiments on the NYUv2 development split."""
from __future__ import annotations

from itertools import product

import cv2
import h5py
import numpy as np

from protocol import (CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, OUTPUT, ROOT, SEED, calibration,
                      current_depth, cv_tables, dev_core, document, event, fingerprints,
                      mean_by, raw_mapping, save_rgb, scene_sample)

CLIP = (.001, 10.)


def inverse_plane(depth, box, active=None):
    x, y, width, height = box
    patch = np.array(depth[y:y + height, x:x + width], dtype=np.float64)
    yy, xx = np.indices(patch.shape, dtype=np.float64)
    if active is None:
        active = np.ones(patch.shape, dtype=bool)
    design = np.stack((xx / width, yy / height, np.ones_like(xx)), axis=-1)[active]
    values = patch[active]
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError('Plane fit requires finite positive depth on the common mask')
    inverse = 1 / values
    coeff = np.linalg.solve(design.T @ design, design.T @ inverse)
    fit = design @ coeff
    return values, inverse, fit


def reference_planes(gt):
    """Select candidate interior windows without consulting model predictions."""
    candidates = []
    for x, y in product((57, 163, 269, 375, 481), (59, 151, 243, 335)):
        box = (x, y, 104, 96)
        patch = gt[y:y + 96:3, x:x + 104:3]
        valid = dev_core.valid_gt(patch)
        if valid.mean() < .995:
            continue
        values, inv, fit = inverse_plane(patch, (0, 0, patch.shape[1], patch.shape[0]), valid)
        p95 = np.quantile(np.abs(inv - fit), .95) / inv.mean()
        if p95 > .035 or fit.min() <= 0:
            continue
        near, far = np.quantile(1 / fit, [.05, .95])
        span = (far - near) / np.median(values)
        candidates.append(dict(box=box, reference_span=float(span), reference_residual_p95=float(p95)))
    return candidates


def clicks_from_rgb(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = np.hypot(dx, dy)
    local = cv2.blur(strength, (15, 15))
    grid_y, grid_x = np.mgrid[100:381:20, 105:536:20]
    y, x = grid_y.ravel(), grid_x.ravel()
    distance = np.hypot((x - 320) / 640, (y - 240) / 480)
    quiet = np.argmin(local[y, x] + .16 * distance)
    nearby = cv2.dilate(cv2.blur(strength, (5, 5)), np.ones((29, 29), np.uint8))
    edge = np.argmax(nearby[y, x] - 1.45 * local[y, x] - .1 * distance)
    return {'center': [320, 240], 'quiet_rgb': [int(x[quiet]), int(y[quiet])],
            'near_rgb_edge': [int(x[edge]), int(y[edge])]}


def prepare(path, prepared):
    ids, groups, folds, models, reference = cv_tables()
    prior = document(OLD_INPUTS)
    paths = [OLD_INPUTS, dev_core.legacy.SPLITS, OLD / 'calibration-risk-003/risk_strict.csv',
             OLD / 'calibration-risk-003/outer_models.json', OLD / 'CURRENT_METHODS.json',
             ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001/RESULTS.json']
    hashes = fingerprints(paths)
    assert hashes[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == prior['split_sha256']
    pool = scene_sample(ids, groups, folds, 195)
    dev_core.legacy.assert_development(pool)
    candidates = []
    clicks = {}
    with h5py.File(DATA, 'r') as data:
        for image_id in pool:
            choices = reference_planes(data['depths'][image_id].T)
            for category, subset in [
                ('slanted', [row for row in choices if row['reference_span'] >= .14]),
                ('low_span', [row for row in choices if .009 <= row['reference_span'] < .075]),
            ]:
                if subset:
                    best = max(subset, key=lambda row: row['reference_span'] - 3 * row['reference_residual_p95'])
                    candidates.append(dict(id=image_id, scene=groups[image_id], fold=folds[image_id],
                                           category=category, **best))
            clicks[image_id] = clicks_from_rgb(data['images'][image_id].transpose(2, 1, 0))
    used = set()

    def select(slanted, low_span):
        selected = []
        for category, target in [('slanted', slanted), ('low_span', low_span)]:
            matches = [row for row in candidates if row['category'] == category and row['id'] not in used]
            picked = matches[:target]
            selected.extend(picked)
            used.update(row['id'] for row in picked)
        return selected

    initial = select(19, 6)
    if len(initial) != 25:
        raise ValueError(f'Only {len(initial)} reference windows meet initial selection')
    extension = select(50, 18)
    for image_id, rgb, gt, raw in dev_core.nyu_rows(pool[:3], rgb=True):
        file = DEVELOPMENT / 'raw_predictions' / f'{image_id:04d}.npy'
        assert dev_core.legacy.sha(file) == prior['prediction_sha256'][str(image_id)]
        strict, model = current_depth(raw, image_id, folds, models, rgb)
        clipped = np.clip(strict, *CLIP)
        assert np.array_equal(clipped.astype(np.float32), calibration.apply(raw, model))
        assert abs(dev_core.metrics(clipped, gt)['AbsRel'] - float(reference[image_id]['AbsRel'])) < 2e-7
    samples = dict(selection_seed=SEED, development_only=True, input_sha256=hashes,
                   reference_only_selection_ids=pool, verified_prediction_spots=pool[:3],
                   plane_initial=initial, plane_expansion=extension, card_initial=pool[:24],
                   card_expansion=pool[24:124], crop_initial=pool[80:105], crop_expansion=pool[105:155],
                   clicks=clicks, grouping='one image per recorded scene ID; physical room independence unverified')
    dev_core.dump(path / 'samples.json', samples)
    return dict(reference_pool=len(pool), initial_planes=len(initial), extra_planes=len(extension),
                cards=24, crops=25, development_ids_confirmed=len(ids), preexisting_scores_reproduced=3)


def plane_measure(depth, gt, box):
    x, y, width, height = box
    active = dev_core.valid_gt(gt[y:y+height, x:x+width])
    g, g_inverse, g_fit = inverse_plane(gt, box, active)
    values, inverse, fit = inverse_plane(depth, box, active)
    scale = g_inverse.mean()
    residual = np.sqrt(np.mean((inverse-fit)**2))
    return dict(curvature=float(residual / scale), intrinsic_curvature=float(residual / inverse.mean()),
                plane_offset=float(np.sqrt(np.mean((fit-g_fit)**2)) / scale),
                patch_AbsRel=float(np.mean(np.abs(values-g) / g)),
                clip_fraction=float(np.mean((values <= CLIP[0]) | (values >= CLIP[1]))),
                pixels=int(active.sum()))


def synthetic_planes(path, models):
    yy, xx = np.indices((480, 640), dtype=np.float64)
    model = models['all']['risk_strict']
    results, profiles = [], {}
    for name, near, far in [('fronto_parallel', 2, 2), ('small_slant', 2, 2.4), ('wide_slant', 1.2, 6.5)]:
        fraction = .82 * xx / 639 + .18 * yy / 479
        depth = 1 / ((1-fraction) / near + fraction / far)
        features = calibration.features(depth.astype(np.float32))
        corrected = raw_mapping(depth, model, features)
        endpoints = raw_mapping(np.array([near, far], np.float32), model, features)
        if near == far:
            alternative = depth * float(endpoints[0]) / near
        else:
            a = (1/float(endpoints[0]) - 1/float(endpoints[1])) / (1/near - 1/far)
            b = 1/float(endpoints[0]) - a/near
            alternative = 1/(a/depth+b)
            assert np.allclose(alternative[[0, -1], [0, -1]], endpoints, atol=1e-6)
        choices = {'original': depth, 'uniform': .91*depth, 'current': corrected,
                   'endpoint_matched_inverse_affine': alternative}
        for method, values in choices.items():
            assert values.min() > CLIP[0] and values.max() < CLIP[1]
            row = plane_measure(values, depth, (0, 0, 640, 480))
            results.append(dict(scene=name, method=method, **row))
            if method != 'current':
                assert row['curvature'] < 1e-10
        profiles[name] = {key: item[240, ::4].tolist() for key, item in choices.items()}
    dev_core.csvout(path / 'synthetic_planes.csv', results)
    dev_core.dump(path / 'synthetic_profiles.json', profiles)
    return results


def uniform_scales(ids, folds):
    """Fit a common depth multiplier per training split with an AbsRel weighted median."""
    samples = []
    rng = np.random.default_rng(SEED)
    for image_id, _, gt, depth in dev_core.nyu_rows(ids):
        g, p = gt[CI].ravel(), depth[CI].ravel()
        valid = np.flatnonzero(dev_core.valid_gt(g))
        chosen = rng.choice(valid, min(512, len(valid)), replace=False)
        samples.append((folds[image_id], g[chosen] / p[chosen], p[chosen] / g[chosen] / len(chosen)))
    result = {}
    for fold in sorted(set(folds.values())):
        ratios = np.concatenate([row[1] for row in samples if row[0] != fold])
        weights = np.concatenate([row[2] for row in samples if row[0] != fold])
        order = np.argsort(ratios)
        cumulative = np.cumsum(weights[order])
        result[fold] = float(ratios[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])
    return result


def card_box(x, y):
    return x - 40, y - 27, 81, 55


def card_scores(depth, original, gt, point, operation):
    x, y = point
    left, top, width, height = card_box(x, y)
    area = np.s_[top:top+height, left:left+width]
    offset = {'click': 0., 'offset': .5, 'fixed_2m': None}[operation]
    anchor_valid = bool(dev_core.valid_gt(gt[y, x]))
    if offset is not None and not anchor_valid:
        return None
    reference_plane = 2. if offset is None else float(gt[y, x]) + offset
    predicted_plane = 2. if offset is None else float(depth[y, x]) + offset
    original_plane = 2. if offset is None else float(original[y, x]) + offset
    reference_ok = dev_core.valid_gt(gt[area])
    valid = reference_ok & (np.abs(gt[area]-reference_plane) > .03)
    target = gt[area] < reference_plane
    answer = depth[area] < predicted_plane
    baseline = original[area] < original_plane
    wrong = valid & (answer != target)
    wrong_original = valid & (baseline != target)
    foreground, background = valid & target, valid & ~target
    return dict(pixels=int(valid.sum()), near_tie_excluded=int((reference_ok & ~valid).sum()),
                unavailable_pixels=int((~reference_ok).sum()), reference_foreground=int(foreground.sum()),
                reference_background=int(background.sum()), wrong=int(wrong.sum()),
                miss=int((foreground & ~answer).sum()), over=int((background & answer).sum()),
                fixed=int((wrong_original & ~wrong).sum()), created=int((wrong & ~wrong_original).sum()),
                answer_changed=int((valid & (answer != baseline)).sum()),
                error_rate=float(wrong.sum()/valid.sum()) if valid.any() else None,
                width_rel_error=abs(float(gt[y,x])/float(depth[y,x])-1) if anchor_valid else None)


def card_image(rgb, depth, point, offset, box=None):
    x, y = point
    left, top, width, height = card_box(x, y) if box is None else box
    area = np.s_[top:top+height, left:left+width]
    visible = depth[area] >= float(depth[y,x]) + offset
    out = rgb.copy()
    tile = out[area]
    fill = np.full_like(tile, (232, 175, 61))
    fill[::9] = [41, 83, 116]
    fill[:, ::11] = [41, 83, 116]
    tile[visible] = fill[visible]
    return out


def panel(path, images, labels):
    rendered = []
    for picture, title in zip(images, labels, strict=True):
        frame = cv2.copyMakeBorder(picture, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28,28,28))
        cv2.putText(frame, title, (8,18), cv2.FONT_HERSHEY_SIMPLEX, .49, (245,245,245), 1, cv2.LINE_AA)
        rendered.append(frame)
    save_rgb(path, np.hstack(rendered))


def synthetic_card(path):
    rgb = np.full((180, 240, 3), (76, 104, 135), np.uint8)
    depth = np.full(rgb.shape[:2], 2.8, np.float32)
    rgb[:, 124:] = [113, 117, 96]
    depth[:, 124:] = 1.6
    focus = (118, 88)
    rgb[46:120, 104:123] = [112, 133, 171]
    depth[46:120, 104:123] = 2.
    biased = depth * np.float32(1.2)
    images, widths = [], []
    for estimate in (depth, biased, biased / np.float32(1.2)):
        width = round(220 * .20 / float(estimate[focus[1],focus[0]]))
        widths.append(width)
        box = (focus[0]-width//2, focus[1]-14, width, 29)
        images.append(card_image(rgb, estimate, focus, 0, box=box))
    visible = depth[74:103, 107:129] >= 2.
    assert widths == [22, 18, 22] and visible[:, :17].all() and not visible[:, 17:].any()
    panel(path / 'card_known_camera.png', images, ['Reference 22 px', 'Biased 18 px', 'Corrected 22 px'])
    return dict(width_m=.2, focal_length_px=220, widths_px=widths, reference_visible_pixels=int(visible.sum()))


def summarize_cards(rows, prefix):
    selected = [row for row in rows if row['operation'] == prefix]
    result = mean_by(selected, 'method', ['error_rate', 'width_rel_error'])
    for method, item in result.items():
        method_rows = [row for row in selected if row['method'] == method]
        for field in ('pixels', 'near_tie_excluded', 'unavailable_pixels', 'reference_foreground',
                      'reference_background', 'wrong', 'miss', 'over', 'fixed', 'created', 'answer_changed'):
            item[field] = sum(row[field] for row in method_rows)
        item['miss_rate'] = item['miss']/item['reference_foreground'] if item['reference_foreground'] else None
        item['over_rate'] = item['over']/item['reference_background'] if item['reference_background'] else None
    return result


def compare_sets(path, samples, groups, folds, models, scales, plane_set, card_set, alternative=None):
    wanted = sorted({row['id'] for row in plane_set} | set(card_set))
    planes_by_id = {row['id']: row for row in plane_set}
    plane_rows, operations, tiles, metrics = [], [], [], []
    for image_id, rgb, gt, raw in dev_core.nyu_rows(wanted, rgb=True):
        strict, _ = current_depth(raw, image_id, folds, models, rgb)
        choices = {'raw': raw, 'uniform': scales[folds[image_id]]*raw, 'strict': strict}
        if alternative is not None:
            choices['inverse_affine'] = alternative(image_id, raw)
        if not all(np.isfinite(d).all() and d.min() > 0 for d in choices.values()):
            raise ValueError(f'Invalid prediction for development ID {image_id}')
        info = dict(id=image_id, scene=groups[image_id], fold=folds[image_id])
        for name, depth in choices.items():
            metrics.append(dict(**info, method=name, **dev_core.metrics(depth, gt)))
        if image_id in planes_by_id:
            chosen = planes_by_id[image_id]
            box = chosen['box']
            for name, depth in choices.items():
                for phase, z in (('preclip', depth), ('course_clip', np.clip(depth, *CLIP))):
                    plane_rows.append({**info, **chosen, 'method': name, 'clip': phase,
                                       **plane_measure(z, gt, box)})
            x, y, w, h = box
            if len(tiles) < 25:
                preview = cv2.rectangle(rgb.copy(), (x,y), (x+w,y+h), (255,203,36), 3)
                preview = cv2.resize(preview, (224,168), interpolation=cv2.INTER_AREA)
                cv2.putText(preview, f'{image_id} {chosen["category"]}', (7,14), cv2.FONT_HERSHEY_SIMPLEX,
                            .43, (255,255,255), 1)
                tiles.append(preview)
            if len(tiles) <= 5:
                center_y = y + h//2
                dev_core.dump(path / f'plane_profile_{image_id:04}.json',
                              {'id': image_id, 'box': box, 'row': center_y,
                               'profiles': {'reference': gt[center_y,x:x+w],
                                            **{key: val[center_y,x:x+w] for key,val in choices.items()}}})
        if image_id in card_set:
            for click, point in samples['clicks'][str(image_id)].items():
                for name, depth in choices.items():
                    for operation in ('click', 'offset', 'fixed_2m'):
                        score = card_scores(depth, raw, gt, point, operation)
                        if score is not None:
                            operations.append(dict(**info, method=name, click=click, x=point[0], y=point[1],
                                                   operation=operation, **score))
            if image_id in card_set[:4]:
                point = samples['clicks'][str(image_id)]['near_rgb_edge']
                x, y = point
                previews = [rgb, card_image(rgb,raw,point,.5), card_image(rgb,strict,point,.5),
                            card_image(rgb,gt,point,.5)]
                previews = [item[y-70:y+71,x-99:x+100] for item in previews]
                panel(path / f'card_id{image_id:04}.png', previews, ['RGB','Original','Calibration','Reference'])
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        save_rgb(path / 'plane_reference_contact.png',
                 np.vstack([np.hstack(tiles[index:index+5]) for index in range(0, len(tiles), 5)]))
    dev_core.csvout(path / 'planes.csv', plane_rows)
    dev_core.csvout(path / 'cards.csv', operations)
    dev_core.csvout(path / 'image_metrics.csv', metrics)
    fields = ['curvature', 'intrinsic_curvature', 'plane_offset', 'patch_AbsRel', 'clip_fraction']
    raw_planes = [r for r in plane_rows if r['clip'] == 'preclip']
    return dict(planes=mean_by(raw_planes,'method',fields),
                slanted=mean_by([r for r in raw_planes if r['category']=='slanted'],'method',fields),
                cards={p:summarize_cards(operations,p) for p in ('click','offset','fixed_2m')},
                plane_images=len(plane_set), card_images=len(card_set))


def first_pass(path, prepared):
    samples = document(prepared / 'samples.json')
    ids, groups, folds, models, _ = cv_tables()
    scales = uniform_scales(ids, folds)
    dev_core.dump(path / 'uniform_scales.json', scales)
    synthetic = synthetic_planes(path, models)
    known_camera = synthetic_card(path)
    result = compare_sets(path, samples, groups, folds, models, scales,
                          samples['plane_initial'], samples['card_initial'])
    result.update(synthetic_planes=synthetic, known_camera=known_camera, uniform_scales=scales)
    assert result['cards']['click']['strict']['answer_changed'] == 0
    event('nyu_first_pass', planes=result['plane_images'], cards=result['card_images'])
    return result


def affine_parameters(features, params, maximum):
    coeff = np.tanh(features @ params)
    return 1 + .28*coeff[...,0], .52*coeff[...,1]/maximum


def affine_features(depth):
    return calibration.features(depth)[:12], max(10., float(depth.max()))


def inverse_affine_training(ids, folds):
    """One fixed regularized fit per fold; uses a positive monotone mapping."""
    from scipy.optimize import minimize
    collected = []
    rng = np.random.default_rng(SEED+15)
    for image_id, _, gt, depth in dev_core.nyu_rows(ids):
        p,g = depth[CI].ravel(),gt[CI].ravel()
        valid = np.flatnonzero(dev_core.valid_gt(g))
        chosen = rng.choice(valid,512,replace=len(valid)<512)
        feat,maximum = affine_features(depth)
        collected.append((folds[image_id],feat,maximum,p[chosen],g[chosen]))
    all_folds = np.array([r[0] for r in collected])
    features = np.array([r[1] for r in collected])
    maximum = np.array([r[2] for r in collected])
    predictions = np.array([r[3] for r in collected],dtype=np.float64)
    reference = np.array([r[4] for r in collected],dtype=np.float64)
    result = {}
    for fold in sorted(set(all_folds)):
        train = all_folds != fold
        x = features[train]
        mu,sd = x.mean(axis=0),np.maximum(x.std(axis=0),1e-6)
        design = np.column_stack([np.ones(train.sum()), np.clip((x-mu)/sd,-5,5)])
        p,g = predictions[train],reference[train]
        top = maximum[train]
        normalized_depth = p/top[:,None]

        def objective(flat):
            param = flat.reshape(13,2)
            factors = np.tanh(design@param)
            denominator = 1 + .28*factors[:,0,None] + .52*factors[:,1,None]*normalized_depth
            output = p/denominator
            error = (np.clip(output,*CLIP)-g)/g
            loss = np.hypot(error,.001)
            penalty = .007*np.sum(param[1:]**2)
            gradient = np.where((output>CLIP[0])&(output<CLIP[1]),error/loss/g,0)
            gradient *= -output/denominator
            param_gradient = np.stack([.28*gradient.mean(axis=1),
                                       .52*(gradient*normalized_depth).mean(axis=1)],axis=1)
            jac = design.T @ (param_gradient*(1-factors**2)) / len(p)
            jac[1:] += .014*param[1:]
            return loss.mean()+penalty,jac.ravel()

        initial = np.zeros(26)
        initial_loss,_ = objective(initial)
        opt = minimize(objective,initial,jac=True,method='L-BFGS-B',
                       options={'maxiter':120,'gtol':3e-6,'ftol':1e-10})
        if not opt.success or opt.fun >= initial_loss:
            raise ValueError(f'Fold {fold} did not finish fitting: {opt.message}')
        result[str(fold)] = dict(mean=mu,std=sd,parameters=opt.x.reshape(13,2),
                                 training_images=int(train.sum()),iterations=opt.nit,
                                 initial_objective=initial_loss,final_objective=opt.fun)
        event('inverse_affine_fit',fold=int(fold),iterations=opt.nit)
    return result


def affine_apply(depth, settings):
    values,cap = affine_features(depth)
    x = np.r_[1, np.clip((values-settings['mean'])/settings['std'],-5,5)]
    a,b = affine_parameters(x,np.asarray(settings['parameters']),cap)
    q = depth.astype(np.float64)/(a+b*depth)
    assert a > 0 and q.min() > 0 and np.isfinite(q).all()
    return q


def decompose_bending(estimate):
    """Verify affine inverse-depth residual identity on an arbitrary slant."""
    yy,xx = np.indices((480,640),dtype=np.float64)
    input_depth = 1/(.5 + .0004*xx - .00033*yy + .003*np.sin(xx*.19))
    box = (21,34,540,390)
    _,inv,fit = inverse_plane(input_depth,box)
    _,out,out_fit = inverse_plane(affine_apply(input_depth,estimate),box)
    x,cap = affine_features(input_depth)
    x = np.r_[1,np.clip((x-estimate['mean'])/estimate['std'],-5,5)]
    a,_ = affine_parameters(x,np.asarray(estimate['parameters']),cap)
    maximum = float(np.max(np.abs((out-out_fit)-a*(inv-fit))))
    # The model evaluates its denominator with the input image's finite range.
    assert maximum < 1e-6
    return maximum


def expanded(path, prepared):
    samples = document(prepared/'samples.json')
    ids,groups,folds,models,_ = cv_tables()
    scales = {int(f):v for f,v in document(OUTPUT/'nyu-001/uniform_scales.json').items()}
    settings = inverse_affine_training(ids,folds)
    dev_core.dump(path/'affine_outer_models.json',settings)
    settings = document(path/'affine_outer_models.json')
    checks = [decompose_bending(item) for item in settings.values()]

    def apply(image_id,depth):
        return affine_apply(depth,settings[str(folds[image_id])])

    outcome = compare_sets(path,samples,groups,folds,models,scales,samples['plane_expansion'],
                           samples['card_expansion'],alternative=apply)
    paired = {}
    for image_id,rgb,gt,depth in dev_core.nyu_rows(ids,rgb=True):
        strict,_ = current_depth(depth,image_id,folds,models,rgb)
        predictions = dict(raw=depth,strict=strict,uniform=scales[folds[image_id]]*depth,
                           inverse_affine=apply(image_id,depth))
        for name,estimate in predictions.items():
            paired.setdefault(name,[]).append({'id':image_id,'fold':folds[image_id],
                                              'method':name,**dev_core.metrics(estimate,gt)})
    rows = [r for methods in paired.values() for r in methods]
    dev_core.csvout(path/'full_development.csv',rows)
    outcome['full_development'] = mean_by(rows,'method',['AbsRel','RMSE','delta1','near_AbsRel','far_AbsRel'])
    outcome['inverse_plane_residual_identity_max_abs'] = max(checks)
    outcome['status_of_extra_samples'] = 'Separate scene-group samples for this probe, part of previously used NYU development'
    assert outcome['cards']['click']['inverse_affine']['answer_changed'] == 0
    return outcome


def card_structure(path, prepared):
    """Cross the fixed structure candidate with the existing calibration."""
    from structure_refine import inference

    ids,groups,folds,models,_ = cv_tables()
    plan = document(prepared/'samples.json')
    config = document(OLD/'models/structure_recommended.json')['config']
    methods = ('raw','strict','structure','structure_strict_fixed_curve')
    selected = plan['card_expansion']
    scores = []
    for index,(image_id,rgb,gt,depth) in enumerate(dev_core.nyu_rows(selected,rgb=True)):
        file = dev_core.PILOTS/'dav2-001/arrays'/f'{image_id:04d}.npy'
        if not file.is_file():
            file = OLD/'structure-infer-dav2-001/relative'/f'{image_id:04d}.npy'
        guide = np.load(file,allow_pickle=False)
        structure = inference(rgb,depth,guide,config)
        strict, model = current_depth(depth,image_id,folds,models,rgb)
        # Hold the per-image coefficients fixed across the structure toggle.
        features = calibration.features(depth,rgb if model.get('requires_rgb') else None)
        combined = raw_mapping(structure,model,features)
        predictions=dict(zip(methods,(depth,strict,structure,combined),strict=True))
        for click,point in plan['clicks'][str(image_id)].items():
            for operation in ('click','offset','fixed_2m'):
                for name,estimate in predictions.items():
                    result=card_scores(estimate,depth,gt,point,operation)
                    if result:
                        scores.append(dict(id=image_id,scene=groups[image_id],click=click,operation=operation,
                                           method=name,**result))
        if index%25==0:
            event('card_structure',done=index+1,total=len(selected))
    dev_core.csvout(path/'four_way_cards.csv',scores)
    summary={name:summarize_cards(scores,name) for name in ('click','offset','fixed_2m')}
    assert summary['click'][methods[1]]['answer_changed']==0
    assert summary['click'][methods[2]]['answer_changed']==summary['click'][methods[3]]['answer_changed']
    return dict(images=len(selected),summary=summary,structure_config=config,
                calibration_coefficients='Fixed from original depth for both calibration conditions',
                scope='Existing fixed structure candidate, no refitting and no GT in either input')
