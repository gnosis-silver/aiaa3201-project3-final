"""Reconstruct frozen round-23/24 observations for the local correction experiment."""
from dataclasses import dataclass, replace
import json

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from assets import DATA, PROJECT
from light_field import CENTER, CROP, SIDE, apply_affine, gain_match, linear, plant_mask, radiometry, rect, translate
from research_round22_20261120.estimate import estimate
from research_round22_20261120.scenes import Scene, center, label_samples, noisy_depth, optics, regions
from research_round23_20261120.aperture import reference_and_visibility
from research_round23_20261120.side_view import sensor, side_observation


R23 = PROJECT/'outputs/part3/round23-20261120/side-view-001'
R24 = PROJECT/'outputs/part3/round24-20261120'
FOCUS_NAMES = {'near_focus':'foreground', 'between_focus':'between', 'far_focus':'background'}


@dataclass(frozen=True)
class View:
    name: str
    rgb: np.ndarray
    back_shift: np.ndarray
    front_shift: np.ndarray
    newly_visible: np.ndarray
    source_new: np.ndarray
    withheld: np.ndarray | None = None
    motion: np.ndarray | None = None


@dataclass(frozen=True)
class Example:
    case: str
    kind: str
    noise: str
    rgb: np.ndarray
    layers: object
    inv_depth: np.ndarray
    near_far: tuple
    regions: dict
    area: np.ndarray
    pairs: tuple
    refs: dict
    pupil: np.ndarray
    shifts: dict
    subsample: int
    crop: tuple | None
    hidden: np.ndarray
    hidden_color: np.ndarray
    true_exposure: dict


class Asymmetric(Scene):
    """Add a foreground screen near the narrow rod, on a frozen side."""

    def offset_shape(self, dx, dy):
        center = self.profile + self.spec['slope']*dy
        center = center + self.spec['bend']*np.sin(.20*(self.y+dy)+.4)
        coord = self.x+dx-center
        return (coord+optics.PITCH/2.) % optics.PITCH - optics.PITCH/2.

    def occupancy(self, dx, dy):
        offset = self.offset_shape(dx,dy)
        return (abs(offset) < self.half) | (abs(offset-self.spec['screen']*3.85) < 1.55)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def synthetic_roster(original):
    additions = []
    for texture in ('weave','blocks','fine'):
        template = next(v for v in original if v['case']==f'rod-w2-high-{texture}-curved')
        for index,width in enumerate((1.10,2.60)):
            for sign in (-1,1):
                additions.append(dict(template, case=f'gate-{texture}-{width:g}-{sign:+d}', width_px=width, screen=sign,
                                      seed=41000+12*len(additions)+2*index))
    return [*original,*additions]


def synthetic_inputs(spec, config):
    cv2.setNumThreads(1)
    asymmetric = 'screen' in spec
    scene = Asymmetric(spec) if asymmetric else Scene(spec)
    pupil = np.asarray(config['pupil'])
    offsets = {FOCUS_NAMES[k]:tuple(v) for k,v in config['focus'].items()}
    rgb, alpha = center(scene)
    labels = label_samples(scene, alpha)
    yy,xx = np.indices(alpha.shape)
    valid = (xx>=9)&(xx<alpha.shape[1]-9)&(yy>=8)&(yy<alpha.shape[0]-8)
    dist = scene.distance(xx,yy)
    prior_regions = regions(scene, alpha)
    if asymmetric:
        valid &= dist <= scene.half + 2.8
        pure_background = (alpha==0)&(dist <= scene.half+2.8)
        bands = dict(mixed=(alpha>0)&(alpha<1), near_background=pure_background, edge_band=valid)
    else:
        bands = dict(mixed=prior_regions['mixed'], near_background=prior_regions['background_edge'],
                     edge_band=prior_regions['edge_band'])
    bands = {name:mask&valid for name,mask in bands.items()}
    bands['valid'] = valid
    hidden = (alpha>0.)&valid
    back_rgb = scene.grid.average(scene.background(0.,0.)).astype(np.float32)
    sensors = {d:sensor(scene,d,'actual') for d in (3.,-3.)}
    refs = {}
    true_exposure = {}
    for focus, scales in offsets.items():
        gold, needed, seen = reference_and_visibility(scene, pupil, scales, {d:v[2] for d,v in sensors.items()})
        refs[focus] = {'full':gold}
        true_exposure[focus] = {str(int(d)):(needed, seen[d][1]) for d in sensors}

    for offset, noise in enumerate(('mild','stress')):
        depth = noisy_depth(scene, noise, spec['seed']+offset)
        layers = estimate(rgb,depth,labels,optics.NEAR,optics.FAR)
        pairs = []
        records = {}
        for d, (raw, source_new, _) in sensors.items():
            obs = side_observation(scene,raw,source_new,layers.back,d)
            im_new = scene.grid.average(source_new).astype(np.float32)
            aligned = translate(im_new,(-d,0.)) > .5
            records[d] = View(str(int(d)),obs['side'],np.asarray((-d,0.)),np.asarray((-2*d,0.)),aligned,im_new,
                              obs['withheld'],np.asarray((d,0.)))
        pairs.append(('nominal',records[3.],records[-3.]))
        if noise == 'stress':
            delta = .75 if (spec['seed']//2)%2==0 else -.75
            plus, minus = (replace(records[d], back_shift=records[d].back_shift+np.asarray((delta,0.))) for d in (3.,-3.))
            pairs.append(('offset',plus,minus))
        group = 'asymmetric' if asymmetric else 'printed' if spec['plane'] else 'rod'
        yield Example(spec['case'],group,noise,rgb,layers,1./depth,(1./optics.NEAR,1./optics.FAR),bands,valid,
                      tuple(pairs),refs,pupil,offsets,scene.grid.subsample,None,hidden,back_rgb,true_exposure)


def selected_views(path, ids):
    """Decode only the two-view prediction inputs from the archived ZIP."""
    from zipfile import ZipFile
    with ZipFile(path) as archive:
        names = {int(n.split('_')[1]):n for n in archive.namelist() if n.startswith('jpg_')}
        return {k:cv2.imdecode(np.frombuffer(archive.read(names[k]),np.uint8), cv2.IMREAD_COLOR)[...,::-1].copy() for k in ids}


def real_examples():
    cv2.setNumThreads(1)
    folder = R24/'light-field-001'
    g = load(folder/'geometry.json')
    shifts = {z['id']:np.asarray(z['board_shift_px']) for z in g['calibration']}
    front = {z['id']:shifts[z['id']]+g['near_relative_slope']*np.asarray(z['uv']) for z in g['calibration']}
    motions = {z['id']:np.asarray(z['uv']) for z in g['calibration']}
    removals = {z['id']:np.asarray(z['removal_shift_px']) for z in g['calibration']}
    ids = (CENTER,*SIDE)
    src, clear = (selected_views(DATA/'stanford'/f'{n}.zip',ids) for n in ('cds','cds_without_plant'))
    common = linear(src[CENTER])
    frames, clean, masks = {}, {}, {}
    for i in ids:
        a,b = linear(src[i]),linear(clear[i])
        frames[i],_ = radiometry(a,common,shifts[i])
        fix,_ = radiometry(b,a,removals[i])
        clean[i] = apply_affine(translate(fix,removals[i]),gain_match(translate(a,shifts[i]),common))
        masks[i] = plant_mask(frames[i],clean[i])
    anchors = {z['case']:(1./z['near_m'],1./z['far_m']) for z in load(R24/'mono-001/depth_diagnostics.json')}
    crop = rect(CROP)
    with np.load(folder/'cds.npz',allow_pickle=False) as reference, np.load(R24/'mono-001/cds-mono.npz',allow_pickle=False) as mono:
        real_masks = {k[5:]:reference[k] for k in reference.files if k.startswith('mask_')}
        real_masks['near_background'] = real_masks['near_background'].copy()
        real_masks['mixed'] = real_masks.pop('mixed_edge_proxy')
        real_masks['edge_band'] = real_masks['near_background']|real_masks['mixed']
        area = np.zeros(common.shape[:2],bool)
        area[crop] = real_masks['valid']
        assert np.array_equal(frames[CENTER][crop],reference['input'])
        assert np.array_equal(masks[CENTER][crop],reference['true_plant'])
        for name, views in (('plants',frames),('flat_control',clean)):
            near,far = anchors[name]
            d = mono[f'{name}__depth']
            l,t,r,b = CROP
            full = np.pad(d,((t,common.shape[0]-b),(l,common.shape[1]-r)),mode='edge')
            layers = estimate(views[CENTER],full,np.zeros_like(full,dtype=np.int8),1./near,1./far)
            old_alpha = mono[f'{name}__alpha']
            # Use the saved full-context coverage inside the crop, including its boundary.
            layers.coverage[crop] = old_alpha
            hidden = masks[CENTER]&area if name == 'plants' else np.zeros_like(area)
            by_side = {}
            for i in SIDE:
                if name == 'plants':
                    source_new = (translate(masks[CENTER].astype(np.float32),-shifts[i])>.5)&~masks[i]
                    dist = distance_transform_edt(~masks[i]).astype(np.float32)
                    visible = hidden&(translate(dist,shifts[i])>2.)
                else:
                    source_new = np.zeros_like(area)
                    visible = source_new
                by_side[i] = View(str(i),views[i],shifts[i],front[i],visible,source_new.astype(np.float32), motion=motions[i])
            pairs = tuple((f'{i}-{j}',by_side[i],by_side[j]) for i,j in ((50,54),(49,55),(48,56)))
            pairs += (('50-54-offset',replace(by_side[50],back_shift=shifts[50]+np.asarray((.75,0.))),
                                     replace(by_side[54],back_shift=shifts[54]+np.asarray((.75,0.)))),)
            refs = {f:{short:reference[f'{name}__{f}__{key}'] for short,key in (('full','reference'),('a','split_a'),('b','split_b'))}
                    for f in ('foreground','background')}
            relative = {i:front[i]-shifts[i] for i in g['pupil']}
            yield Example(name,'real' if name=='plants' else 'real_printed','mono',views[CENTER],layers,1./full,(near,far),
                          real_masks,area,pairs,refs,np.asarray(g['pupil']),relative,1,CROP,hidden,clean[CENTER],{})
