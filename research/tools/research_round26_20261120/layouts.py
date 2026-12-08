"""Generate holdout occluders and capture shared near/far observations."""
from dataclasses import replace
from itertools import product

import cv2
import numpy as np

from common import R25, load
from research_round22_20261120.estimate import estimate
from research_round22_20261120.scenes import Scene, center, label_samples, noisy_depth, optics, regions
from research_round23_20261120.side_view import sensor
from research_round25_20261120.datasets import Asymmetric, Example, FOCUS_NAMES, View
from light_field import translate


class Holdout(Asymmetric):
    def occupancy(self, dx, dy):
        offset = self.offset_shape(dx, dy)
        y = self.y+dy
        sign = self.spec['screen']
        if self.spec['shape'] == 'slant-stop':
            middle = sign*(4.05 + .075*(y-25.))
            blocker = (np.abs(offset-middle) < 1.45) & (y <= 31.5)
        else:
            middle = sign*np.where(y <= 24.5, 3.55, -4.65)
            blocker = (np.abs(offset-middle) < 1.35) & ((y < 22.5) | (y >= 27.))
        return (np.abs(offset) < self.half) | blocker


def roster():
    old = load(R25/'local-001/roster.json')
    base = []
    for item in old['layouts']:
        name = 'printed' if item['plane'] else 'old_screen' if 'screen' in item else 'rod'
        base.append(dict(item, group=name))
    for i, (shape, texture, width, sign) in enumerate(product(('slant-stop','split'), ('weave','blocks','fine'),
                                                           (.90,2.25), (-1,1))):
        pattern = 'slanted' if shape == 'slant-stop' else 'curved'
        template = next(s for s in old['layouts'] if s['case'] == f'rod-w2-high-{texture}-{pattern}')
        base.append(dict(template, case=f'hold-{shape}-{texture}-{width:g}-{sign:+}', width_px=width, screen=sign,
                         seed=65300+i*20, shape=shape, group='holdout'))
    return dict(layouts=base,pupil=old['pupil'],focus=old['focus'])


def truth_bundle(scene,pupil,shifts,side_observed):
    """Reference rays, plus which central-hidden locations each side actually supplies."""
    grid = scene.grid
    one = scene.occupancy(0.,0.)
    counted = {}
    refs = {}
    for name, (sf,sb) in shifts.items():
        rgb = np.zeros((*grid.high_shape,3),np.float64)
        need = np.zeros(grid.high_shape,np.uint16)
        seen = {str(d): np.zeros(grid.high_shape,np.uint16) for d in side_observed}
        pure = {str(d):s for d, s in side_observed.items()}
        for u,v in pupil:
            xf,yf,xb,yb = sf*u,sf*v,sb*u,sb*v
            front = scene.occupancy(xf,yf) if sf else one
            back_hidden = scene.occupancy(xb,yb) if sb else one
            rgb += np.where(front[...,None],scene.foreground(xf,yf),scene.background(xb,yb))
            needed = ~front & back_hidden
            need += needed
            if needed.any():
                n = grid.index(xb,yb)
                for d, support in pure.items():
                    dx = float(d)
                    valid_x = (grid.x+xb-dx>=-.5)&(grid.x+xb-dx<grid.width-.5)
                    visible = ~scene.occupancy(xb+dx,yb)
                    seen[d] += needed & visible & support[n] & valid_x[None,:]
        length = len(pupil)
        refs[name] = {'full': np.float32(grid.average(rgb)/length)}
        mass = np.float32(grid.average(need)/length)
        counted[name] = {side:(mass, np.float32(grid.average(value)/length)) for side,value in seen.items()}
    return refs,counted


def synthetic_examples(spec, config):
    cv2.setNumThreads(1)
    group = spec['group']
    scene = Holdout(spec) if group == 'holdout' else Asymmetric(spec) if group == 'old_screen' else Scene(spec)
    pupil = np.asarray(config['pupil'])
    shifts = {FOCUS_NAMES[key]:tuple(v) for key,v in config['focus'].items()}
    rgb,alpha = center(scene)
    labels = label_samples(scene,alpha)
    yy,xx = np.indices(alpha.shape)
    valid = (xx>=9)&(xx<alpha.shape[1]-9)&(yy>=8)&(yy<alpha.shape[0]-8)
    distance = scene.distance(xx,yy)
    scoring = regions(scene,alpha)
    if group in ('old_screen','holdout'):
        valid &= distance <= scene.half+2.8
        near_background = (alpha==0.)&(distance<=scene.half+2.8)
        mixed = (alpha>0.)&(alpha<1.)
    else:
        near_background,mixed = scoring['background_edge'],scoring['mixed']
    regions_ = dict(valid=valid,near_background=valid&near_background,mixed=valid&mixed)
    raw_views,pure = {},{}
    for d in (3,-3):
        samples,new,clean = sensor(scene,d,'actual')
        raw_side = np.float32(scene.grid.average(samples))
        mask = translate(np.float32(scene.grid.average(new)),(-d,0.)) > .50
        raw_views[d] = View(str(d),raw_side,np.array((-d,0.)),np.array((-2*d,0.)),valid&mask,new,motion=np.array((d,0.)))
        pure[d] = translate(clean.astype(np.float32),(-d,0.))>.99
    refs,exposure = truth_bundle(scene,pupil,shifts,pure)
    hidden = valid&(alpha>0)
    background = np.float32(scene.grid.average(scene.background(0,0.)))
    for j,noise in enumerate(('mild','stress')):
        depth = noisy_depth(scene,noise,spec['seed']+j)
        layers = estimate(rgb,depth,labels,optics.NEAR,optics.FAR)
        pairs = [('nominal',raw_views[3],raw_views[-3])]
        if group == 'holdout' and noise == 'stress':
            error = .75 if (spec['seed']//20)%2 else -.75
            pairs.append(('offset',*(replace(raw_views[d],back_shift=raw_views[d].back_shift+np.array((error,0.))) for d in (3,-3))))
        yield Example(spec['case'],group,noise,rgb,layers,1./depth,(1./optics.NEAR,1./optics.FAR),regions_,valid,
                      tuple(pairs),refs,pupil,shifts,scene.grid.subsample,None,hidden,background,exposure)
