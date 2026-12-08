"""Bounded causal fusion in a fixed normalized relative-depth coordinate.

No inference, dataset paths, scene names or ground truth are used here.
"""
import numpy as np
import cv2

RECOMMENDED=dict(weight=.75,cap=.02,edge_cap=.003,edges=True)

def fuse(current,warped_previous,allowed,confidence,config):
    current=np.asarray(current,dtype=np.float32);previous=np.asarray(warped_previous,dtype=np.float32)
    if current.shape!=previous.shape or current.ndim!=2 or not np.isfinite(current).all() or not np.isfinite(previous).all():
        raise ValueError('finite matching2D depth frames required')
    allowed=np.asarray(allowed,dtype=bool);confidence=np.asarray(confidence,dtype=np.float32)
    if allowed.shape!=current.shape or confidence.shape!=current.shape or not np.isfinite(confidence).all():
        raise ValueError('matching finite confidence and visibility mask required')
    confidence=np.clip(confidence,0,1)
    gx=cv2.Sobel(current,cv2.CV_32F,1,0)/8;gy=cv2.Sobel(current,cv2.CV_32F,0,1)/8
    edge=np.hypot(gx,gy);ew=np.exp(-np.square(edge/.03))
    weight=float(config.get('weight',0))
    if not 0<=weight<=1:raise ValueError('weight outside[0,1]')
    gate=weight*np.asarray(allowed,dtype=np.float32)
    if 'threshold' in config:
        if config['threshold']<=0:raise ValueError('threshold must be positive')
        gate=weight*confidence*np.exp(-np.square((previous-current)/config['threshold']))
        if config.get('edges'):gate*=.25+.75*ew
    if 'cap' in config:
        if config['cap']<=0:raise ValueError('cap must be positive')
        if not 0<config.get('edge_cap',config['cap'])<=config['cap']:raise ValueError('edge cap must lie in(0,cap]')
        gate=weight*confidence*(.25+.75*ew) if config.get('edges') else weight*confidence
    delta=gate*(previous-current)
    if 'cap' in config:
        cap=np.where(edge>.03,config.get('edge_cap',config['cap']),config['cap'])
        delta=np.clip(delta,-cap,cap)
    # Explicit runtime reset protects out-of-frame/newly visible/occluded pixels.
    delta=np.where(allowed,delta,0).astype(np.float32)
    q=(current+delta).astype(np.float32)
    return q
