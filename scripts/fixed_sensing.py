"""Fixed cameras. No scene labels, object IDs, class dimensions, poses or array of bottle templates."""
import math

import cv2
import numpy as np

from station import PICK_BOUNDS, TABLE_Z
from run_pick_place import save_rgb


def segments(depth, origin, fovy, *, tray=False):
    """Fit anonymous connected foreground above the surface in registered depth."""
    h, w = depth.shape
    f = .5*h/math.tan(math.radians(fovy)/2.)
    u = np.arange(w)[None,:] - (w-1)/2
    v = (h-1)/2 - np.arange(h)[:,None]
    valid = np.isfinite(depth) & (depth>0.)
    zcam = np.where(valid, depth, 0.)
    x = origin[0]+u*zcam/f
    y = origin[1]+v*zcam/f
    z = origin[2]-zcam-(0. if tray else TABLE_Z)
    if tray:
        # Inset from the walls, four corner tags and the low cradle.
        roi = (abs(x)<.103) & (abs(y)<.078) & ~((abs(x)>.081)&(abs(y)>.058))
    else:
        xa,xb,ya,yb = PICK_BOUNDS
        roi = (x>xa)&(x<xb)&(y>ya)&(y<yb)
    mask = (valid & roi & (z>.018)).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for i in range(1,n):
        x0,y0,width,height,count = map(int,stats[i])
        if count<25:
            continue
        part = ids==i
        # Use the same upper-surface centroid for every shape, independent of its size/paint.
        peak = float(np.percentile(z[part], 97))
        cap = part & (z >= peak-.0006)
        if int(cap.sum())<6:
            cap = part & (z >= peak-.003)
        rows,cols = np.nonzero(cap)
        if len(rows)==0:
            continue
        result.append(dict(center_xy_m=[float(x[cap].mean()),float(y[cap].mean())],
                           center_px=[float(cols.mean()),float(rows.mean())],
                           height_m=float(np.median(z[cap])), box_px=[x0,y0,width,height],
                           area_px=count))
    return result


def project(obj, pose, shape):
    h,w = shape[:2]
    f = .5*h/math.tan(math.radians(pose['fovy'])/2)
    x,y = obj['center_xy_m']
    def point(z):
        vec = np.array([x,y,TABLE_Z+z])-pose['origin']
        a,b,c = np.asarray(pose['rotation']).reshape(3,3).T @ vec
        if c>=0:
            raise ValueError('Camera faces away from work area')
        return [round((w-1)/2-f*a/c),round((h-1)/2+f*b/c)]
    return point(obj['height_m']), point(0.)


def numbered_image(rgb, pose, centers):
    """One exposure. Perspective projection and overlays only; never move a camera."""
    h,w = rgb.shape[:2]
    view = rgb.copy()
    marked = []
    for obj in centers:
        top, base = project(obj,pose,view.shape)
        marked.append(dict(obj,top_px=top,base_px=base))
    marked.sort(key=lambda obj: obj['top_px'][0])
    for index,obj in enumerate(marked,1):
        obj['slot'] = index
        x,y = obj['top_px']
        if not (40 < x < w-40 and 95 < y < h-10 and 0 < obj['base_px'][1] < h):
            raise ValueError('Outside fixed view')
        if index>1 and x-marked[index-2]['top_px'][0]<80:
            raise ValueError('Overlapping views')
        cv2.line(view,(x,y-35),(x,y-7),(255,215,70),3,cv2.LINE_AA)
        cv2.circle(view,(x,y-59),28,(255,215,70),-1,cv2.LINE_AA)
        cv2.circle(view,(x,y-59),25,(16,35,53),-1,cv2.LINE_AA)
        cv2.putText(view,str(index),(x-11,y-47),cv2.FONT_HERSHEY_SIMPLEX,1.08,(255,255,255),3,cv2.LINE_AA)
    return view,marked


def fixed_input(model, data, folder, centers):
    import mujoco
    cam = model.camera("sorting_fixed")
    if int(cam.bodyid[0])!=0 or int(cam.mode[0])!=int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED):
        raise ValueError("Non-fixed camera")
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot,cam.quat)
    pose = dict(camera="sorting_fixed",origin=cam.pos.tolist(),rotation=rot.tolist(),fovy=float(cam.fovy[0]))
    with mujoco.Renderer(model,height=960,width=1280) as renderer:
        renderer.update_scene(data,camera="sorting_fixed")
        rgb=renderer.render().copy()
    save_rgb(folder/'sorting_fixed.png',rgb)
    view,ordered=numbered_image(rgb,pose,centers)
    return view,ordered,pose


def overlay(rgb, objects, chosen=None, message=''):
    frame=rgb.copy()
    for item in objects:
        x,y,w,h=item['box_px']
        color=(73,255,162) if item is chosen else (255,201,64)
        cv2.rectangle(frame,(x-4,y-4),(x+w+4,y+h+4),color,2)
        if 'slot' in item:
            cv2.putText(frame,str(item['slot']),(x,y-12),cv2.FONT_HERSHEY_SIMPLEX,.65,(27,44,58),2)
        if item is chosen:
            cv2.drawMarker(frame,tuple(map(round,item['center_px'])),color,cv2.MARKER_CROSS,18,2)
    cv2.rectangle(frame,(0,0),(frame.shape[1]-1,30),(18,35,54),-1)
    cv2.putText(frame,message,(10,21),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
    return frame


def removal_matches(before, slot, after):
    if len(after)!=len(before)-1:
        return False
    left=list(after)
    for obj in before:
        if slot==obj['slot']:
            continue
        matches=[j for j,o in enumerate(left) if math.dist(o['center_xy_m'],obj['center_xy_m'])<.012]
        if len(matches)!=1:
            return False
        left.pop(matches[0])
    return not left


def in_tray(objects, decision, picked, removal_ok):
    """Identity follows the selected slot, not a catalog lookup. Verify single-object continuity."""
    out=dict(ok=False,label=None,center_basket_xy_m=None,candidates=objects)
    if not objects:
        return dict(out,reason="empty_basket")
    if len(objects)!=1 or not picked or not removal_ok:
        return dict(out,reason="unconfirmed_transfer")
    one=objects[0]
    x,y=one["center_xy_m"]
    if abs(x)>.064 or abs(y)>.042 or abs(one["height_m"]-picked["height_m"])>.005:
        return dict(out,reason="transfer_geometry_mismatch")
    return dict(out,ok=True,label=decision,center_basket_xy_m=[x,y],reason="tracked_transfer")


def inspect_frame(model,data,renderer,selector,mode,rgb,depth,origin,fovy):
    from visual_loading import capture
    folder=selector.output
    if mode=="pickup":
        raise ValueError("Qwen pickup requires a wrist RGB-D exposure")
    if mode!="basket":
        raise ValueError("Unknown camera mode")
    if selector.picked and selector.removal_ok is None:
        # After the arm has parked, the top camera should see precisely the other slots.
        table_rgb,table_depth=capture(renderer,data,"pharmacy_camera")
        cam=model.camera("pharmacy_camera")
        after=segments(table_depth,cam.pos.copy(),float(cam.fovy[0]))
        save_rgb(folder/"pickup_after.png",table_rgb)
        np.save(folder/"pickup_after_depth_m.npy",table_depth,allow_pickle=False)
        selector.removal_ok=removal_matches(selector.ordered,selector.picked["slot"],after)
        selector.info["removal_ok"]=selector.removal_ok
        selector.info["remaining_xy_m"]=[a["center_xy_m"] for a in after]
    from cargo_vision import observe
    return observe(rgb,depth,selector.target,fovy=fovy,selector=selector)
