"""Wrist RGB-D to anonymous table instances and a geometry-driven parallel jaw grasp."""
import math
import cv2
import numpy as np
from wrist_sensing import _cloud, _top_center


def plane_and_support(world, valid):
    """RANSAC over the central image, then fit the dominant near-horizontal support."""
    h,w=valid.shape
    sample=world[h//4:3*h//4:7,w//5:4*w//5:7][valid[h//4:3*h//4:7,w//5:4*w//5:7]]
    if len(sample)<150:
        raise ValueError("TABLE_DEPTH_MISSING")
    rng=np.random.default_rng(643)
    best=0
    for p,q,r in sample[rng.integers(len(sample),size=(90,3))]:
        n=np.cross(q-p,r-p)
        if abs(n[2])<1e-6 or abs(n[2]) < .985*np.linalg.norm(n):
            continue
        n/=n[2]
        inliers=np.abs(sample@n-p@n)<.0028
        count=int(inliers.sum())
        if count>best:
            best,points=count,sample[inliers]
    if best<.28*len(sample):
        raise ValueError("TABLE_PLANE_UNCERTAIN")
    a,b,c=np.linalg.lstsq(np.c_[points[:,:2],np.ones(best)],points[:,2],rcond=None)[0]
    x,y,z=np.moveaxis(world,-1,0)
    dz=z-(a*x+b*y+c)
    mask=(valid & (abs(dz)<.003)).astype('uint8')
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("NO_TABLE")
    curve=max(contours,key=cv2.contourArea)
    if cv2.contourArea(curve)<.085*h*w:
        raise ValueError("TABLE_TOO_SMALL")
    cols,rows=curve[:,0,:].T
    hull=cv2.convexHull(np.float32(world[rows,cols,:2]))
    planar=cv2.approxPolyDP(hull,.003,True).reshape(-1,2)
    inside=valid.copy()
    for p,q in zip(planar,np.roll(planar,-1,axis=0)):
        dx,dy=q-p
        inside &= dx*(y-p[1])-dy*(x-p[0]) > .004*math.hypot(dx,dy)
    if len(planar)<3 or inside.sum()<.08*h*w:
        raise ValueError("WORK_SURFACE_UNCERTAIN")
    # Inclination larger than the vertical gripper can accommodate is refused.
    if math.hypot(a,b)>.04:
        raise ValueError("TABLE_TOO_STEEP")
    return dz,inside,dict(abc=[float(a),float(b),float(c)],outline_xy_m=planar.tolist(),
                          inlier_ratio=best/len(sample))


def measure(depth, pose):
    world,valid,_=_cloud(depth,pose['origin'],pose['rotation'],pose['fovy'])
    valid &= depth > .12  # mask the wrist housing / near blind zone
    height,inside,plane=plane_and_support(world,valid)
    fg=(inside & (height>.014)).astype('uint8')
    n,ids,stats,_=cv2.connectedComponentsWithStats(fg)
    found=[]
    for i in range(1,n):
        u,v,w,h,area=map(int,stats[i])
        if area<60:
            continue
        cut=np.s_[v:v+h,u:u+w]
        obj=ids[cut]==i
        ph=height[cut]
        peak=float(np.percentile(ph[obj],99))
        if peak>.19 or u<=0 or v<=0 or u+w>=depth.shape[1] or v+h>=depth.shape[0]:
            raise ValueError("OCCLUDED_OR_CLIPPED")
        # Estimate the upper face without any catalog dimensions or color templates.
        top=obj & (abs(ph-peak)<.0012)
        if top.sum()<12:
            raise ValueError("UNKNOWN_TOP")
        xy=world[cut][top,:2]
        center=_top_center(xy)
        z=float(np.median(ph[top]))
        support=world[cut][obj,:2]
        radius=float(np.percentile(np.linalg.norm(support-center,axis=1),99))
        yy,xx=np.nonzero(top)
        a,b,c=plane['abc']
        found.append(dict(center_xy_m=center.tolist(),height_m=z,table_z_m=float(a*center[0]+b*center[1]+c),
                          center_px=[float(u+xx.mean()),float(v+yy.mean())],box_px=[u,v,w,h],area_px=area,
                          radius_m=radius))
    found.sort(key=lambda it:it["center_px"][0])
    for i,it in enumerate(found,1):
        it["slot"]=i
    return found,plane


def numbered_input(rgb, depth, pose):
    if rgb.shape[:2]!=depth.shape or pose.get('camera')!='wrist_camera':
        raise ValueError("UNREGISTERED")
    items,plane=measure(depth,pose)
    if not items:
        raise ValueError("NO_CANDIDATES")
    pose['surface']=plane
    return draw(rgb,items),items


def draw(rgb,items,chosen=None):
    im=rgb.copy()
    for item in items:
        x,y=map(round,item['center_px'])
        slot=item['slot']
        color=(36,238,191) if slot==chosen else (255,205,65)
        if y<74:
            raise ValueError("NO_SPACE_FOR_SLOT")
        cv2.line(im,(x,y-5),(x,y-35),color,3,cv2.LINE_AA)
        cv2.circle(im,(x,y-48),24,color,-1,cv2.LINE_AA)
        cv2.circle(im,(x,y-48),21,(8,25,40),-1,cv2.LINE_AA)
        cv2.putText(im,str(slot),(x-10,y-38),cv2.FONT_HERSHEY_SIMPLEX,.94,(255,255,255),2,cv2.LINE_AA)
    return im


def plan_grasp(obj,items):
    """Vertical approach to an upright object; score finger sweeps in the XY plane."""
    h,r=obj['height_m'],obj['radius_m']
    if not (.012<r<.039 and .04<h<.14):
        raise ValueError("UNSUPPORTED_GRIP_GEOMETRY")
    # Stay below the shoulder, with clearance between the pad and table.
    grip=.42*h
    if grip<.021 or grip>h-.014:
        raise ValueError("NO_GRIP_BAND")
    p=np.asarray(obj['center_xy_m'])
    # Radial arm approach and the two symmetric closing directions are considered.
    preferred=math.atan2(-p[0],p[1])
    best=None
    for yaw in np.radians(np.arange(-40,41,5)):
        u=np.array([math.cos(yaw), math.sin(yaw)])
        v=np.array([-u[1],u[0]])
        gaps=[]
        for other in items:
            if other['slot']==obj['slot']:
                continue
            d=np.array(other['center_xy_m'])-p
            # Distance to swept open-jaw envelope including finger padding.
            gaps.append(math.hypot(max(0.,abs(d@u)-.060),max(0.,abs(d@v)-.019))-other['radius_m'])
        gap=min(gaps,default=.12)
        score=min(gap,.04)-.055*abs(yaw-preferred)
        if gap>.006 and (best is None or score>best[0]):
            best=(score,float(yaw),gap)
    if best is None:
        raise ValueError("FINGER_CORRIDOR_BLOCKED")
    return dict(grasp_world_m=[*p.tolist(),obj["table_z_m"]+grip],height_above_surface_m=grip,
                close_yaw_world_rad=best[1],clearance_m=best[2],height_fraction=.42)
