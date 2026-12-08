"""Project and ray-cast fixed boxes from a translated, aimed camera."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import cv2


@dataclass(frozen=True)
class Box:
    low: tuple[float,float,float]
    high: tuple[float,float,float]

    def __post_init__(self):
        assert self.low[2]>0 and all(a<b for a,b in zip(self.low,self.high,strict=True))

    @property
    def corners(self):
        return np.asarray(list(product(*zip(self.low,self.high,strict=True))),dtype=np.float64)


@dataclass(frozen=True)
class View:
    center: np.ndarray
    rotation: np.ndarray
    fx: float=265.
    fy: float=265.
    cx: float=319.5
    cy: float=179.5
    width: int=640
    height: int=360
    label: str=""
    radius_m: float=0.
    azimuth_deg: float=0.

    def project(self,points):
        camera=(np.asarray(points,dtype=np.float64)-self.center)@self.rotation.T
        uv=camera[...,:2]/camera[...,2:]*(self.fx,self.fy)+(self.cx,self.cy)
        return uv,camera[...,2]

    def rays(self,region):
        y,x=np.indices((region[0].stop-region[0].start,region[1].stop-region[1].start),dtype=np.float64)
        x+=region[1].start; y+=region[0].start
        camera=np.stack(((x-self.cx)/self.fx,(y-self.cy)/self.fy,np.ones_like(x)),axis=-1)
        return camera@self.rotation


@dataclass(frozen=True)
class Rays:
    region: tuple[slice,slice]
    enter: np.ndarray
    leave: np.ndarray
    inside: np.ndarray
    fully_visible: bool


def aim(center,target,baseline,angle,label):
    forward=(target-center).astype(np.float64)
    forward/=np.linalg.norm(forward)
    up=np.array((0.,-1.,0.))
    right=np.cross(forward,up)
    right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    return View(center,np.stack((right,down,forward)),label=label,radius_m=baseline,azimuth_deg=angle)


def candidates(target):
    result=[]
    for radius in (.45,.68,1.):
        for angle in range(0,360,45):
            radians=np.deg2rad(angle)
            center=np.array((radius*np.cos(radians),radius*np.sin(radians),0.),dtype=np.float64)
            result.append(aim(center,np.asarray(target,dtype=np.float64),radius,angle,f"orbit_{radius:.2f}_{angle:03}"))
    return result


def fixed_right(target):
    center=np.array((.4,0.,0.),dtype=np.float64)
    target=np.asarray(target,dtype=np.float64)
    rotation=np.eye(3)
    return View(center,rotation,label="fixed_parallel_right",radius_m=.4,azimuth_deg=0.)


def intersects(origin,direction,box):
    low,high=np.asarray(box.low),np.asarray(box.high)
    parallel=abs(direction)<1e-12
    safe=np.where(parallel,1.,direction)
    first=(low-origin)/safe
    last=(high-origin)/safe
    origin_inside=(origin>=low)&(origin<=high)
    lo=np.where(parallel&origin_inside,-np.inf,np.minimum(first,last))
    hi=np.where(parallel&origin_inside,np.inf,np.maximum(first,last))
    lo=np.where(parallel&~origin_inside,np.inf,lo)
    hi=np.where(parallel&~origin_inside,-np.inf,hi)
    enter=np.maximum(np.maximum(lo[...,0],lo[...,1]),np.maximum(lo[...,2],0.))
    leave=np.minimum(np.minimum(hi[...,0],hi[...,1]),hi[...,2])
    valid=(enter<=leave)&np.isfinite(leave)
    return np.where(valid,enter,np.inf),np.where(valid,leave,-np.inf)


def footprint(view,box):
    uv,z=view.project(box.corners)
    assert np.all(z>0)
    u0,v0=uv.min(axis=0);u1,v1=uv.max(axis=0)
    fully=(-.5<=u0<=u1<=view.width-.5 and -.5<=v0<=v1<=view.height-.5)
    x0=max(0,int(np.ceil(u0)));x1=min(view.width,int(np.floor(u1))+1)
    y0=max(0,int(np.ceil(v0)));y1=min(view.height,int(np.floor(v1))+1)
    region=(slice(y0,max(y0,y1)),slice(x0,max(x0,x1)))
    directions=view.rays(region)
    enter,leave=intersects(view.center,directions,box)
    return Rays(region,enter,leave,enter<=leave,bool(fully))


def first_faces(view,objects,background_z=4.):
    y,x=np.indices((view.height,view.width),dtype=np.float64)
    region=(slice(0,view.height),slice(0,view.width))
    directions=view.rays(region)
    z=np.full((view.height,view.width),np.inf)
    labels=np.full((view.height,view.width),-1,dtype=np.int16)
    for index,box in enumerate(objects):
        enter,leave=intersects(view.center,directions,box)
        visible=np.isfinite(enter)&(enter<z)
        z[visible]=enter[visible]
        labels[visible]=index
    background=np.divide(background_z,directions[...,2],out=np.full_like(z,np.inf),where=directions[...,2]>0)
    z=np.minimum(z,background)
    labels[z==background]=-2
    return z,labels


def evidence(depth,view,box,tolerance=.02):
    area=footprint(view,box)
    local=np.asarray(depth[area.region],dtype=np.float64)
    valid=area.inside&np.isfinite(local)&(local>0)
    inside=valid&(local>area.enter+tolerance)&(local<area.leave-tolerance)
    through=valid&(local>area.leave+tolerance)
    screened=valid&(local<area.enter-tolerance)
    total=int(area.inside.sum())
    state="hit" if inside.any() else "clear" if area.fully_visible and int(through.sum())==total else "unknown"
    return area,dict(state=state,rays=total,hit=int(inside.sum()),clear=int(through.sum()),blocked=int(screened.sum()),
                     unresolved=int((area.inside&~(inside|through|screened)).sum()),fully_visible=area.fully_visible),inside,through


def plan_score(source_view,depth,query,candidate,margin=.02,splat_radius=3):
    source=footprint(source_view,query)
    local=np.asarray(depth[source.region],dtype=np.float64)
    blockers=source.inside&np.isfinite(local)&(local>0)&(local<source.enter-margin)
    if not blockers.any():
        target=footprint(candidate,query)
        return dict(score=1.,predicted_rays=int(target.inside.sum()),predicted_blocked=0,source_occluder_points=0)
    yy,xx=np.nonzero(blockers)
    x0,y0=source.region[1].start,source.region[0].start
    u=xx+x0;v=yy+y0;z=local[blockers]
    ray_camera=np.stack(((u-source_view.cx)/source_view.fx,(v-source_view.cy)/source_view.fy,np.ones_like(z)),axis=1)
    points=source_view.center+ray_camera@source_view.rotation*z[:,None]
    uv,zc=candidate.project(points)
    target=footprint(candidate,query)
    x1,y1=target.region[1].start,target.region[0].start
    cx=np.rint(uv[:,0]).astype(np.int64)-x1
    cy=np.rint(uv[:,1]).astype(np.int64)-y1
    valid=(cx>=0)&(cy>=0)&(cx<target.inside.shape[1])&(cy<target.inside.shape[0])&(zc>0)
    valid &= target.inside[np.clip(cy,0,target.inside.shape[0]-1),np.clip(cx,0,target.inside.shape[1]-1)]
    local_entry=target.enter[np.clip(cy,0,target.enter.shape[0]-1),np.clip(cx,0,target.enter.shape[1]-1)]
    valid &= zc<local_entry-margin
    mask=np.zeros(target.inside.shape,dtype=np.uint8)
    mask[cy[valid],cx[valid]]=1
    if splat_radius:
        size=2*splat_radius+1
        mask=cv2.dilate(mask,np.ones((size,size),np.uint8))
    masked=(mask>0)&target.inside
    n=int(target.inside.sum())
    blocked=int(masked.sum())
    return dict(score=(n-blocked)/n if n else 0.,predicted_rays=n,predicted_blocked=blocked,
                source_occluder_points=len(u))
