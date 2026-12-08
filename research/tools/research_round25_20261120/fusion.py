"""Input-only confidence maps and common-aperture rendering primitives."""
from dataclasses import dataclass

import cv2
import numpy as np

from light_field import translate
from research_round23_20261120.aperture import transport


MIN_CHANGE = .0025
MIN_EXPOSURE = .015
FRACTIONS = (.15, .35, .70, 1.)
METHODS = ('random', 'magnitude', 'visibility', 'local_residual', 'perturbation', 'oracle')


@dataclass(frozen=True)
class SideColors:
    back: np.ndarray
    hidden_probability: np.ndarray
    reliability: np.ndarray
    stability: np.ndarray
    preview_score: float
    center_score: float


def blur(values, sigma=3.):
    return cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)


def coverage_gates(coverage, foreground_shift, background_shift):
    source_alpha = translate(coverage, -np.asarray(foreground_shift))
    confidence = np.clip((.30-source_alpha) / .25, 0., 1.)
    h, w = coverage.shape
    x = np.arange(w, dtype=np.float32)[None, :] + background_shift[0]
    y = np.arange(h, dtype=np.float32)[:, None] + background_shift[1]
    interior = (x >= 0.) & (x <= w-1) & (y >= 0.) & (y <= h-1)
    far = translate(confidence, background_shift) * interior
    gate = np.clip((coverage-.11) / .38, 0., 1.)
    return confidence, far, gate, interior


def geometry_score(coverage, foreground_shift, background_shift, area):
    _, far, gate, _ = coverage_gates(coverage, foreground_shift, background_shift)
    return float(np.sum((far*gate)[area], dtype=np.float64))


def photometric_reliability(center, aligned, shared, sigma=3.):
    mass = blur(shared, sigma)
    residue = np.abs(center-aligned).mean(axis=2)
    robust = np.minimum(residue, .15)
    mean = blur(shared*robust, sigma) / np.maximum(mass, 1.e-6)
    reliability = .15 + .85*np.clip(mass/.20, 0., 1.)*np.exp(-mean/.045)
    return reliability.astype(np.float32)


def updated_color(source, back, confidence, support, exposure, shift):
    weighted = np.asarray(source * confidence[..., None], np.float32)
    warped = translate(weighted, shift) / np.maximum(support[..., None], 1.e-6)
    return back + exposure[...,None]*(warped-back), warped, weighted


def side_back(center, source, alpha, back, shift, front, area):
    confidence, far, gate, inside = coverage_gates(alpha, front, shift)
    exposure = far * gate
    edited, warped, weighted = updated_color(source,back,confidence,far,exposure,shift)
    mutually_visible = np.clip((.27-alpha)/.22, 0., 1.) * far
    reliability = photometric_reliability(center, translate(source, shift), mutually_visible)
    error = np.zeros(alpha.shape, np.float32)
    for step in ((-.5,0.),(.5,0.),(0.,-.5),(0.,.5)):
        moved = shift + np.asarray(step)
        local = translate(confidence, moved)
        color = translate(weighted, moved) / np.maximum(local[..., None], 1.e-6)
        difference = np.abs(warped-color).mean(axis=2) + .20 * np.maximum(far-local, 0.)
        error += difference * .25
    stability = np.where(inside, np.exp(-error/.065), 0.).astype(np.float32)

    size = (max(1, center.shape[1]//4), max(1, center.shape[0]//4))
    short_center = cv2.resize(center, size, interpolation=cv2.INTER_AREA)
    short_side = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    zoom = np.asarray(size) / np.asarray((center.shape[1], center.shape[0]))
    short = cv2.resize(mutually_visible, size, interpolation=cv2.INTER_AREA)
    preview = photometric_reliability(short_center, translate(short_side, shift*zoom), short, 1.2)
    preview = cv2.resize(preview, (center.shape[1], center.shape[0]), interpolation=cv2.INTER_LINEAR)
    return SideColors(edited, exposure, reliability, stability,
                      float(np.sum((exposure*preview)[area], dtype=np.float64)),
                      float(np.sum(exposure[area], dtype=np.float64)))


def depth_radius(near, far, inverse_depth, focus):
    """Interpolate 17 shared-kernel defocus scales, including the zero-blur image."""
    focus_value = {'foreground': near, 'between': (near+far)/2., 'background': far}[focus]
    normalized = np.clip((inverse_depth-far) / (near-far), 0., 1.)
    radius = np.abs(normalized - (focus_value-far)/(near-far))
    return np.float32(radius * 16)


def single_kernel(image, radius, relative, weights, exact_offsets=None):
    shape = image.shape[:2]
    fractions = np.floor(radius).astype(np.intp)
    r = np.arange(shape[0])[:, None]
    c = np.arange(shape[1])[None, :]
    stack = [image]
    for scale in np.arange(1,17)/16.:
        before = np.zeros_like(image, dtype=np.float64)
        if exact_offsets is not None:
            samples, counts = exact_offsets(scale)
            for (x,y), w in zip(samples, counts):
                yi = (r+y).clip(0,shape[0]-1)
                xi = (c+x).clip(0,shape[1]-1)
                before += w*image[yi,xi]
        else:
            for off, w in zip(relative, weights):
                before += w*translate(image, off*scale)
        stack.append(before.astype(np.float32))
    stack = np.asarray(stack)
    f = (radius-fractions)[...,None]
    return np.float32(stack[fractions,r,c]*(1.-f) + stack[np.minimum(fractions+1,16),r,c]*f)


def synthetic_aperture(layers, backgrounds, props, pupil, scales, subsample):
    near, matrix = transport(layers, pupil, scales, subsample)
    height, width = near.shape[:2]
    colors = {key: np.float32(near + (matrix @ value.reshape(-1,3)).reshape(height,width,3)) for key,value in backgrounds.items()}
    fields = {key: np.float32((matrix @ value.ravel()).reshape(height,width)) for key,value in props.items()}
    return colors, fields


def measured_aperture(layers, backgrounds, props, offsets, focus):
    a = layers.coverage
    pm = a[..., None]*layers.front
    if focus == 'foreground':
        rest = 1.-a
        def project(value):
            total = np.zeros_like(value, dtype=np.float64)
            for offset in offsets:
                total += translate(value, offset)
            return total/len(offsets)
    else:
        pm = np.mean([translate(pm,-t) for t in offsets], axis=0, dtype=np.float64)
        rest = 1.-np.mean([translate(a,-t) for t in offsets], axis=0, dtype=np.float64)
        def project(value):
            return value
    colors = {k: np.float32(pm + rest[...,None]*project(v)) for k,v in backgrounds.items()}
    return colors, {k: np.float32(rest*project(v)) for k,v in props.items()}
