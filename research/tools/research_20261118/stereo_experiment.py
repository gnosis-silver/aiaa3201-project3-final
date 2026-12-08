"""Stereo correlated-error stress and right-image evidence for fixed hole candidates."""
from __future__ import annotations

import sys

import cv2
import numpy as np

from protocol import OLD, ROOT, SEED, dev_core, document, event, mean_by
from nyu_experiments import panel

sys.path.insert(0, str(ROOT / 'tools/part3_development'))
from stereo_runtime import BASE, anchor_signals, apply_prepared, fields, prepare, robust_alignment, usable
from stereo_develop import family, parse_middlebury_calibration, read_pfm

DATASET = ROOT / 'sources/datasets/middlebury-pilot'
CACHE = dev_core.PILOTS / 'stereo-002/arrays'
WIDTH, HEIGHT = 315, 216
PILOT = ['Adirondack', 'Jadeplant', 'Piano', 'Teddy']


def gray(rgb):
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255


def search(left, right, disparities, direction):
    """Best patch match, runner-up outside the same peak, and peak margin."""
    y, x = np.indices(left.shape,dtype=np.float32)
    costs = []
    half = 2
    for d in disparities:
        xx = x + np.float32(direction*d)
        aligned = cv2.remap(right,xx,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        cost = cv2.boxFilter(np.abs(left-aligned),cv2.CV_32F,(5,5),normalize=True)
        cost[(xx < half)|(xx > left.shape[1]-1-half)|(x<half)|(x>left.shape[1]-1-half)] = 1e3
        costs.append(cost)
    volume = np.stack(costs)
    index = volume.argmin(axis=0)
    best = np.take_along_axis(volume, index[None],axis=0)[0]
    offsets = np.abs(disparities[:,None,None]-disparities[index][None])
    np.putmask(volume, offsets <= 2, np.inf)
    second = volume.min(axis=0)
    return disparities[index].astype(np.float32),best,second-best


def right_evidence(left, right, ndisp):
    a,b = gray(left),gray(right)
    low,high = 1,min(left.shape[1]//2,int(ndisp))
    disparities = np.arange(low,high+1,dtype=np.int32)
    d,cost,gap = search(a,b,disparities,-1)
    reverse,rcost,rgap = search(b,a,disparities,1)
    y,x = np.indices(d.shape,dtype=np.float32)
    x_in_right = x-d
    def sample(image):
        return cv2.remap(image,x_in_right,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    back,other_gap = sample(reverse),sample(rgap)
    geometric = ((x_in_right>=3)&(x_in_right<d.shape[1]-3)&(abs(back-d)<=1)
                 &(cost<.15)&(sample(rcost)<.15))
    strength = np.where(geometric,np.minimum(gap,other_gap),0)
    strength[~np.isfinite(strength)] = 0
    return d,strength,a,b


def candidate_cost(a,b,d):
    y,x = np.indices(d.shape,dtype=np.float32)
    xx = x-d
    aligned = cv2.remap(b,xx,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    error = cv2.blur(np.abs(a-aligned),(5,5))
    return np.where((xx>=2)&(xx<b.shape[1]-2),error,1.).astype(np.float32)


def add_coherent_errors(d, trusted, hole_box, fraction, magnitude, clustered, seed):
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(trusted & (d > .5))
    count = max(1,int(len(eligible)*fraction))
    count = min(count,len(eligible))
    if clustered:
        y,x = np.unravel_index(eligible,d.shape)
        x0,y0,x1,y1 = hole_box
        distance = ((x-(x0+x1)/2)/d.shape[1])**2 + ((y-(y0+y1)/2)/d.shape[0])**2
        selected = eligible[np.argsort(distance,kind='stable')[:count]]
    else:
        selected = rng.choice(eligible,count,replace=False)
    result = d.copy()
    result.ravel()[selected] += magnitude
    assert int((result!=d).sum()) == count
    return result,count


def synthetic_inputs(marker=False):
    period = 12
    y,x = np.indices((HEIGHT,WIDTH),dtype=np.float32)
    disparity = (9 + .047*y + .018*x).astype(np.float32)
    # A constant-disparity band makes repeated patterns genuinely ambiguous.
    disparity[60:155] = 16
    illumination = .47 + .20*np.sin(2*np.pi*x/period) + .08*np.cos(y*.21)
    left = np.uint8(np.clip(illumination*255,0,255))
    right = left.copy()
    for row in range(HEIGHT):
        if 60 <= row < 155:
            right[row] = left[row,(np.arange(WIDTH)+16)%WIDTH]
        else:
            xx = np.arange(WIDTH,dtype=np.float32)
            source = np.minimum((xx+9+.047*row)/(1-.018),WIDTH-1)
            right[row] = np.interp(source,xx,left[row]).astype(np.uint8)
    hole = (112,83,203,134)
    if marker:
        rng = np.random.default_rng(SEED)
        sign = cv2.resize(rng.integers(35,220,(17,33),dtype=np.uint8),(99,61),
                          interpolation=cv2.INTER_NEAREST)
        left[78:139,108:207] = sign
        right[78:139,92:191] = sign
    observed = disparity.copy()
    observed[hole[1]:hole[3],hole[0]:hole[2]] = 0
    trusted = observed>0
    bias = 3.5*np.exp(-((x-158)/88)**2-((y-109)/68)**2)
    relative = (disparity+bias+.35*np.sin(x*.03)).astype(np.float32)
    pair = [cv2.cvtColor(im,cv2.COLOR_GRAY2RGB) for im in (left,right)]
    return *pair,observed,relative,trusted,disparity,dict(doffs=0.,ndisp=40),hole


def pair_candidates(left, d, relative, trusted, calib, existing, residual, locked_anchors=False):
    names = sorted({residual['field'],existing['field']})
    if locked_anchors:
        aligned,_ = robust_alignment(relative,d,trusted,calib,BASE)
        if aligned is None:
            raise ValueError('The controlled anchor set could not support alignment')
        propagated = fields(left,aligned,d,trusted,names)
        gates,signals = anchor_signals(left,d,relative,trusted,calib,aligned,propagated)
        prep = dict(mono=aligned,fields=propagated,gates=gates,signals=signals,valid=usable(d,calib))
    else:
        prep = prepare(left,d,relative,trusted,calib,with_surrogate=True,names=names)
    simple = apply_prepared(prep,d,calib,residual['field'],'none',0)
    propagated = apply_prepared(prep,d,calib,residual['field'],'none',residual['amplitude'])
    stats = prep['signals'].get(residual['field'], {})
    signal = stats.get('surrogate_gain_mean')
    # Existing controller supplies the default A/B selector using only the
    # withheld-anchor signal. Its full continuous prediction is separately measured.
    default_b = signal is not None and signal>0
    if existing['gate'] not in prep['gates'][existing['field']]:
        from stereo_runtime import add_refined_gates
        add_refined_gates(prep)
    self_mix = existing.get('self_mix',0)
    current_stats = prep['signals'].get(existing['field'], {})
    amp = (1-self_mix)*existing['amplitude'] + self_mix*current_stats.get('self_amplitude',0)
    current = apply_prepared(prep,d,calib,existing['field'],existing['gate'],amp)
    return simple,propagated,current,default_b,stats


def compare_candidates(left,right,d,gt,calib,candidates,search_result=None,margin=.012):
    expected = usable(d,calib)
    holes = ~expected
    eval_holes = holes & np.isfinite(gt) & (gt>0)
    if not eval_holes.any():
        raise ValueError('No positive-reference stereo hole pixels')
    a,b,current,default_b,stats = candidates
    if search_result is None:
        search_result = right_evidence(left,right,calib['ndisp'])
    match,strength,gleft,gright = search_result
    ca,cb = candidate_cost(gleft,gright,a),candidate_cost(gleft,gright,b)
    photometric = cb<ca
    support = (strength>=margin)&holes
    a_near,b_near = abs(a-match)<=1.5,abs(b-match)<=1.5
    decision = np.full(d.shape,default_b,bool)
    decisive = support&(a_near^b_near)
    decision[decisive] = b_near[decisive]
    switches = holes&(decision!=default_b)
    idx = np.flatnonzero(holes&(photometric!=default_b))
    ranked = idx[np.argsort(-np.abs(ca-cb).ravel()[idx],kind='stable')]
    rate = np.full(d.shape,default_b,bool)
    rate.ravel()[ranked[:switches.sum()]] = not default_b
    masks = dict(naive=photometric,matched_switch_rate=rate,right_verified=decision)
    estimates = dict(simple=a,propagated=b,existing_continuous=current,
                     anchor_choice=b if default_b else a,**{k:np.where(p,b,a) for k,p in masks.items()})
    oracle = np.minimum(abs(a-gt),abs(b-gt))
    known = support&eval_holes
    reference_close = known&(abs(match-gt)<=1.5)
    neither = reference_close&(~a_near)&(~b_near)
    rows = []
    for name,z in estimates.items():
        assert np.array_equal(z[expected],d[expected]) and usable(z,calib).all()
        error = np.abs(z[eval_holes]-gt[eval_holes])
        rows.append(dict(method=name,hole_mae_px=float(error.mean()),coverage=1.0,
                         changed_from_anchor_choice=int((holes&(z!=estimates['anchor_choice'])).sum()),
                         evaluated=int(eval_holes.sum())))
    quality = dict(oracle_mae=float(oracle[eval_holes].mean()),right_supported=int(known.sum()),
                   right_supported_reference_correct=int(reference_close.sum()),
                   matched_reference_outside_two_candidates=int(neither.sum()),
                   tied_without_unique_evidence=int((eval_holes&~support).sum()),
                   holes=int(eval_holes.sum()),left_right_switches=int(switches.sum()),
                   matched_control_switches=int((holes&(rate!=default_b)).sum()),
                   anchor_chose_residual=default_b,
                   surrogate_base_MAE=stats.get('surrogate_baseline_MAE'),
                   surrogate_best_MAE=stats.get('surrogate_best_MAE'),
                   surrogate_gain=stats.get('surrogate_gain_mean'))
    return rows,quality,estimates


def load_scene(scene):
    base = DATASET/'data'/scene
    left,right = [cv2.cvtColor(cv2.imread(str(base/f'im{side}.png')),cv2.COLOR_BGR2RGB) for side in (0,1)]
    calib = parse_middlebury_calibration(base/'calib.txt')
    gt = read_pfm(DATASET/'gt'/scene/'disp0GT.pfm').squeeze()
    with np.load(CACHE/f'{scene}.npz',allow_pickle=False) as saved:
        d,relative,trusted = saved['sgbm'],saved['relative'],saved['trusted'].astype(bool)
    return left,right,d,relative,trusted,gt,calib


def configs(scene):
    lookup = document(OLD/'stereo-003/outer_choices.json')[family(scene)]
    ours = lookup['local_risk_harm0.0']
    old = document(dev_core.OUT/'stereo-006/result.json')['chosen'][family(scene)]
    return ours,old


def disparity_view(d, lower, upper):
    return cv2.applyColorMap(np.uint8(np.clip((d-lower)/max(upper-lower,1e-8),0,1)*255),
                             cv2.COLORMAP_TURBO)[:,:,::-1].copy()


def synthetic_comparison(path, locked_anchors=False):
    left,right,d,relative,trusted,gt,calib,hole = synthetic_inputs()
    marked_left,marked_right,*_ = synthetic_inputs(marker=True)
    rows, diagnostics = [],[]
    existing = dict(field='gaussian20',gate='surrogate_strong',amplitude=1.5,self_mix=0)
    residual = dict(field='gaussian20',amplitude=1.5)
    observations = [('periodic', (left,right)), ('marker', (marked_left,marked_right))]
    evidence = {name:right_evidence(*images,calib['ndisp']) for name,images in observations}
    for fraction in (.10,.22):
        for magnitude in (3.,8.,12.):
            for clustered in (False,True):
                injected,count = add_coherent_errors(d,trusted,hole,fraction,magnitude,clustered,SEED)
                cand = pair_candidates(left,injected,relative,trusted,calib,existing,residual,locked_anchors)
                for cue,images in observations:
                    variants,quality,values = compare_candidates(*images,injected,gt,calib,cand,evidence[cue])
                    info = dict(fraction=fraction,magnitude=magnitude,clustered=clustered,cue=cue,affected=count)
                    rows.extend({**info,**row} for row in variants)
                    diagnostics.append({**info,**quality})
                    if fraction==.22 and magnitude==8. and clustered:
                        display = [images[0],disparity_view(injected,0,35),
                                   disparity_view(values['right_verified'],0,35),disparity_view(gt,0,35)]
                        panel(path/f'synthetic_{cue}.png',display,
                              ['Left RGB','Wrong anchors and hole','Verified choice','Known disparity'])
    dev_core.csvout(path/'synthetic_methods.csv',rows)
    dev_core.csvout(path/'synthetic_evidence.csv',diagnostics)
    paired = {}
    for case in diagnostics:
        if case['cue']=='periodic':
            key = (case['fraction'],case['magnitude'])
            paired.setdefault(key,{})[case['clustered']] = case
    grouped = {}
    for name,cluster in [('random',False),('coherent_block',True)]:
        use = [case[cluster] for case in paired.values()]
        grouped[name] = {key:float(np.mean([record[key] for record in use]))
                         for key in ('surrogate_base_MAE','surrogate_best_MAE','surrogate_gain','oracle_mae')}
        methods = [r for r in rows if r['clustered']==cluster and r['cue']=='periodic']
        grouped[name]['existing_hole_MAE'] = float(np.mean([r['hole_mae_px'] for r in methods
                                                            if r['method']=='existing_continuous']))
    for cue in ('periodic','marker'):
        selected = [r for r in diagnostics if r['cue']==cue]
        support = sum(r['right_supported'] for r in selected)/sum(r['holes'] for r in selected)
        assert support == (0 if cue=='periodic' else 1)
    return dict(setting_pairs=len(paired),summary=grouped,
                methods=mean_by(rows,'method',['hole_mae_px']),
                by_cue={k:mean_by([r for r in rows if r['cue']==k],'method',['hole_mae_px'])
                        for k in ('periodic','marker')})


def scenes_comparison(path, names, margin=.012):
    rows, diagnostics = [],[]
    for ix,scene in enumerate(names):
        left,right,d,relative,trusted,gt,calib = load_scene(scene)
        cand = pair_candidates(left,d,relative,trusted,calib,*configs(scene))
        result,quality,estimates = compare_candidates(left,right,d,gt,calib,cand,margin=margin)
        rows.extend(dict(scene=scene,family=family(scene),**record) for record in result)
        diagnostics.append(dict(scene=scene,family=family(scene),**quality))
        if ix < 2:
            lo,hi = np.quantile(gt[np.isfinite(gt)&(gt>0)],[.01,.99])
            view = [left,disparity_view(d,lo,hi),disparity_view(estimates['anchor_choice'],lo,hi),
                    disparity_view(estimates['right_verified'],lo,hi)]
            panel(path/f'{scene}_comparison.png',view,
                  ['Left RGB','Observed SGBM','Anchor choice','Using right-image evidence'])
        event('stereo_scenes',done=ix+1,total=len(names),scene=scene)
    dev_core.csvout(path/'per_scene.csv',rows)
    dev_core.csvout(path/'right_evidence.csv',diagnostics)
    return dict(scenes=len(names),families=len({family(scene) for scene in names}),
                methods=mean_by(rows,'method',['hole_mae_px','coverage']), evidence=diagnostics)


def first_pass(path, prepared):
    synthetic = synthetic_comparison(path)
    real = scenes_comparison(path,PILOT)
    return dict(synthetic=synthetic,real=real,disparity_margin=.012,
                scope='Middlebury trainQ and synthetic; no reference input to completion')


def expanded(path, prepared):
    return scenes_comparison(path,sorted(item.stem for item in CACHE.glob('*.npz')))


def fixed_anchor_stress(path, prepared):
    """Verify the mechanism with anchor membership fixed across perturbations."""
    synthetic = synthetic_comparison(path,locked_anchors=True)
    observations = []
    for scene in PILOT:
        left,right,d,relative,trusted,gt,calib = load_scene(scene)
        dx = cv2.Sobel(d,cv2.CV_32F,1,0)/8
        dy = cv2.Sobel(d,cv2.CV_32F,0,1)/8
        reliable = trusted & usable(d,calib) & (np.hypot(dx,dy)<2)
        hole = ~usable(d,calib)
        height,width = d.shape
        cells = [(int(x),int(y),int(x+width//4),int(y+height//4))
                 for x in np.linspace(width//8,width*5//8,4)
                 for y in np.linspace(height//8,height*5//8,4)]
        focus = max(cells,key=lambda r:hole[r[1]:r[3],r[0]:r[2]].sum())
        config,old_config = configs(scene)
        evidence = right_evidence(left,right,calib['ndisp'])
        for clustered in (False,True):
            injected,count = add_coherent_errors(d,reliable,focus,.2,4.,clustered,SEED)
            assert np.array_equal(usable(injected,calib),usable(d,calib))
            variants = pair_candidates(left,injected,relative,reliable,calib,config,old_config,True)
            scores,quality,_ = compare_candidates(left,right,injected,gt,calib,variants,evidence)
            observations.append(dict(scene=scene,clustered=clustered,injected=count,anchors=int(reliable.sum()),
                                     existing_hole_mae=next(r['hole_mae_px'] for r in scores
                                                            if r['method']=='existing_continuous'),**quality))
        event('stereo_fixed_anchor',scene=scene)
    dev_core.csvout(path/'real_pressure.csv',observations)
    return dict(synthetic=synthetic,real=observations,real_scenes=len(PILOT),
                controlled_factor='identical input anchor positions and count, equal +4 px error values, different spatial distribution')
