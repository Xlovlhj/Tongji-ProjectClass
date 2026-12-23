"""Three textured, free-standing training bottles and top-view RGB-D sensing.

Dimensions in metres. A bottle body frame is centred on the underside of its
base. See scene/bottles/README.md for the mesh sources and design dimensions.
"""

import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from perception import HUE_BANDS
from station import PICK_BOUNDS


ASSETS = Path(__file__).resolve().parents[1] / "scene" / "bottles"
FILES = {"red": "prescription-pill-bottle", "green": "medicine-syrup-bottle",
         "blue": "eye-drops-bottle"}
COLORS = tuple(FILES)
RADIUS = {"red": .025, "green": .023, "blue": .020}
HEIGHT = {"red": .073, "green": .091, "blue": .081}
GRASP_Z = {"red": .033, "green": .035, "blue": .031}
BODY_HEIGHT = {"red": .052, "green": .056, "blue": .050}
MASS = {"red": .042, "green": .049, "blue": .036}
CAP_RADIUS = {"red": .023, "green": .016, "blue": .015}
SEAL_RADIUS = {"red": .018, "green": .0135, "blue": .008}
SEAL_COLOR = {"red": [.85, .04, .06, 1], "green": [.035, .62, .20, 1],
              "blue": [.05, .25, .92, 1]}
INNER = (.111, .086)


def _asset(spec, color):
    """Read the single uncompressed primitive and diffuse texture in these Mint GLBs."""
    name = "bottle_" + color
    raw = (ASSETS / (FILES[color] + ".glb")).read_bytes()
    n = int.from_bytes(raw[12:16], "little")
    meta = json.loads(raw[20:20+n])
    binary = memoryview(raw)[28+n:]
    primitive = meta["meshes"][0]["primitives"][0]

    def view(i):
        info = meta["bufferViews"][i]
        start = info.get("byteOffset", 0)
        return binary[start:start+info["byteLength"]]

    def array(i, size):
        accessor = meta["accessors"][i]
        dtype = {5126: "<f4", 5125: "<u4"}[accessor["componentType"]]
        return np.frombuffer(view(accessor["bufferView"]), dtype=dtype).reshape(-1, size)

    attrs = primitive["attributes"]
    # GLB uses Y up, MuJoCo Z up. Fit the straight walls to the physical grip
    # cylinder. The original pill bottle has an oversized lid, narrow its lip
    # so the two fingers can pass down to the grip band.
    vertices = array(attrs["POSITION"], 3)[:, [0, 2, 1]].copy()
    vertices[:, 1] *= -1
    z = vertices[:, 2]
    z -= z.min()
    z /= z.max()
    radii = np.linalg.norm(vertices[:, :2], axis=1)
    body_r = np.median(radii[(z > .22) & (z < .45)])
    vertices[:, :2] *= RADIUS[color] / body_r
    if color == "red":
        vertices[:, :2] *= (1 - .24*np.clip((z - .73) / .04, 0., 1.))[:, None]
    z *= HEIGHT[color] - .001
    faces = array(primitive["indices"], 3)
    texcoord = array(attrs["TEXCOORD_0"], 2)
    spec.add_mesh(name=name, uservert=vertices.ravel(), userface=faces.ravel(),
                  usertexcoord=texcoord.ravel(), userfacetexcoord=faces.ravel(),
                  maxhullvert=48, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    jpeg = np.frombuffer(view(meta["images"][0]["bufferView"]), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=512, height=512, nchannel=3, data=rgb.ravel())
    material = spec.add_material(name=name, specular=.23, shininess=.4)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name


def _wrap(spec, body, color):
    """Print a nonclinical teaching label on the cylindrical, blank band."""
    ink = (26, 55, 69)
    accent = tuple(int(v * 200) for v in SEAL_COLOR[color][:3])
    letter, title = {"red": ("A", "TABLETS"), "green": ("B", "SYRUP"),
                     "blue": ("C", "DROPS")}[color]
    label = np.full((240, 480, 3), (249, 248, 241), dtype=np.uint8)
    label[:16] = label[-14:] = accent
    cv2.rectangle(label, (35, 56), (146, 171), accent, -1)
    cv2.putText(label, letter, (53, 148), cv2.FONT_HERSHEY_SIMPLEX, 2.9,
                (254, 253, 246), 7, cv2.LINE_AA)
    cv2.putText(label, "D  /  PHARMACY", (170, 73),
                cv2.FONT_HERSHEY_SIMPLEX, .8, ink, 2, cv2.LINE_AA)
    cv2.putText(label, title, (166, 139), cv2.FONT_HERSHEY_SIMPLEX, 1.54,
                ink, 4, cv2.LINE_AA)
    cv2.putText(label, "DEMO   /   EMPTY", (172, 187),
                cv2.FONT_HERSHEY_SIMPLEX, .75, ink, 2, cv2.LINE_AA)
    # Three repeats keep a name visible at random initial yaw angles.
    name = "wrap_" + color
    spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=480, height=240, nchannel=3, data=label.ravel())
    material = spec.add_material(name=name, specular=.07)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    r = RADIUS[color]+.0003
    low, high = {"red": (.015, .042), "green": (.010, .037), "blue": (.008, .036)}[color]
    vertices, uv, faces = [], [], []
    for sector in range(3):
        for k in range(25):
            angle = (sector + k/24 - .5) * (2*math.pi/3)
            x, y = r * math.sin(angle), -r * math.cos(angle)
            i = len(vertices) // 3
            vertices.extend([x, y, low, x, y, high])
            uv.extend([k/24, 1., k/24, 0.])
            if k > 0:
                faces.extend([i-2, i, i+1, i-2, i+1, i-1])
    spec.add_mesh(name=name, uservert=vertices, userface=faces,
                  usertexcoord=uv, userfacetexcoord=faces,
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name,
                  contype=0, conaffinity=0, mass=0.)


def add_bottles(spec):
    """Add physical bodies to a workstation with the old cartons removed."""
    cylinder = mujoco.mjtGeom.mjGEOM_CYLINDER
    for color, x in zip(COLORS, (-.22, 0, .22)):
        name = "box_" + color
        asset = _asset(spec, color)
        body = spec.worldbody.add_body(name=name, pos=[x, .46, .301])
        body.add_freejoint(name=name + "_joint")
        h = BODY_HEIGHT[color]
        for key, lower, upper, radius, fraction in (
            ("geom", 0., h, RADIUS[color], .85),
            ("cap", h, HEIGHT[color], CAP_RADIUS[color], .15),
        ):
            body.add_geom(name=name + "_" + key, type=cylinder, pos=[0, 0, (upper+lower)/2],
                          size=[radius, (upper-lower)/2, 0], mass=MASS[color]*fraction,
                          rgba=[0, 0, 0, 0], condim=4, friction=[1., .01, .001],
                          solref=[.006, 1], solimp=[.95, .99, .001, .5, 2])
        visual = dict(contype=0, conaffinity=0, mass=0.)
        body.add_geom(name=name + "_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=asset, material=asset, **visual)
        _wrap(spec, body, color)
        body.add_geom(name="label_" + color, type=cylinder, pos=[0, 0, HEIGHT[color]-.001],
                      size=[SEAL_RADIUS[color], .001, 0], rgba=SEAL_COLOR[color], **visual)


def reset_bottles(model, data, seed):
    """Initial conditions only. The detector is never passed a seed or object ID."""
    rng = np.random.default_rng(seed)
    for color, lane in zip(COLORS, rng.permutation([-.22, 0., .22])):
        x = lane + rng.uniform(-.018, .018)
        y = .46 + rng.uniform(-.042, .042)
        yaw = rng.uniform(-math.pi/2, math.pi/2)
        joint = data.joint(f"box_{color}_joint")
        joint.qpos[:] = [x, y, .301, math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        joint.qvel[:] = 0.


def _caps(hsv, xyz, depth, visible, focal):
    """Require a complete circular seal, matching height, and bottle-shaped support."""
    x, y, z = xyz
    found = []
    for color, bands in HUE_BANDS.items():
        mask = np.zeros_like(z, dtype=np.uint8)
        for low, high in bands:
            mask |= cv2.inRange(hsv, (low, 105, 50), (high, 255, 255))
        mask[~(visible & (abs(z - HEIGHT[color]) < .004))] = 0
        n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            col, row, w, h, count = stats[i]
            if count < 14:
                continue
            roi = np.s_[row:row+h, col:col+w]
            selected = ids[roi] == i
            heights = z[roi][selected]
            top = float(np.median(heights))
            if np.percentile(heights, 95) - np.percentile(heights, 5) > .002:
                continue
            pixel_size = float(np.median(depth[roi][selected])) / focal
            radius = SEAL_RADIUS[color]
            fill = count * pixel_size**2 / (math.pi*radius**2)
            if not (.82 < fill < 1.15 and
                    max(abs(w*pixel_size - 2*radius), abs(h*pixel_size - 2*radius)) < .003):
                continue
            cx = float(x[roi][selected].mean())
            cy = float(y[roi][selected].mean())
            # A detached coloured patch has no surrounding bottle silhouette.
            # Check occupied pixels in the projected body, below the seal too.
            support = (x - cx)**2 + (y - cy)**2 < (RADIUS[color]+.001)**2
            occupied = np.count_nonzero(support & (z > .015) & (z < top+.002))
            coverage = float(occupied*pixel_size**2/(math.pi*RADIUS[color]**2))
            if not .71 < coverage < 1.5:
                continue
            rows, cols = np.nonzero(selected)
            found.append(dict(label=color, center_xy_m=[cx, cy], height_m=top,
                              center_px=[float(col+cols.mean()), float(row+rows.mean())],
                              seal_fill=float(fill), body_coverage=coverage,
                              cap_diameter_m=float((w+h)*pixel_size/2)))
    return found


def observe(rgb, depth, target, *, origin, fovy, floor_z, mode):
    """Classify aligned RGB and optical-depth frames from vertical cameras.

    In pickup mode the camera is calibrated in world coordinates. In basket
    mode the calibration is local to the tray, origin=(0, 0, .44), floor_z=0.
    """
    if mode not in ("pickup", "basket") or target not in COLORS:
        raise ValueError("Unknown observation mode or bottle")
    h, w = depth.shape
    focal = .5*h / math.tan(math.radians(fovy)/2)
    valid = np.isfinite(depth) & (depth > 0)
    depth = np.where(valid, depth, 0.)
    u = np.arange(w, dtype=np.float32)[None, :] - (w-1)/2
    v = (h-1)/2 - np.arange(h, dtype=np.float32)[:, None]
    x = origin[0] + u*depth/focal
    y = origin[1] + v*depth/focal
    z = origin[2] - floor_z - depth
    basket = mode == "basket"
    if basket:
        inside = (abs(x) < INNER[0]-.004) & (abs(y) < INNER[1]-.004)
    else:
        xa, xb, ya, yb = PICK_BOUNDS
        inside = (x > xa) & (x < xb) & (y > ya) & (y < yb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    found = _caps(hsv, (x, y, z), depth, valid & inside, focal)
    matches = [c for c in found if c["label"] == target]
    candidate = matches[0] if len(matches) == 1 else None
    result = dict(ok=False, label=None, target=target, source=f"{mode}_camera_rgbd",
                  candidates=found, center_basket_xy_m=None)
    if basket:
        window = ((abs(u)*origin[2]/focal < INNER[0]) & (abs(v)*origin[2]/focal < INNER[1]))
        coverage = float(valid[window].mean())
        result["depth_measured_fraction"] = coverage
        # The empty bottle seat is 12 mm high. Any substantial surface above
        # it must be explained by one and only one bottle.
        # The outer corners are occluded by the four marker tabs. Their
        # projected inner corners lie at |X|=86 mm, |Y|=62 mm.
        tabs = (abs(x) > .084) & (abs(y) > .060)
        foreground = valid & inside & ~tabs & (z > .017)
        if coverage < .98:
            reason = "occluded_or_uncertain"
        elif not found:
            reason = "occluded_or_uncertain" if foreground.any() else "empty_basket"
        elif len(found) > 1:
            reason = "multiple_bottles"
        else:
            item = found[0]
            cx, cy = item["center_xy_m"]
            label = item["label"]
            clearance = min(INNER[0]-abs(cx), INNER[1]-abs(cy)) - RADIUS[label]
            expected = ((x-cx)**2+(y-cy)**2 < (RADIUS[label]+.003)**2) & (z < HEIGHT[label]+.005)
            result.update(label=label, center_basket_xy_m=[cx, cy], inner_wall_clearance_m=clearance)
            if clearance < .001:
                reason = "on_rim_or_outside"
            elif np.count_nonzero(foreground & ~expected) > max(12, int(window.sum()*.003)):
                reason = "occluded_or_uncertain"
            elif label != target:
                reason = "wrong_box"
            else:
                reason = "correct_box"
                result["ok"] = True
    elif candidate is not None:
        # Circular walls allow either closing direction. Derive Z from observed
        # top depth and the class-specific offset between cap and grip band.
        gz = floor_z + candidate["height_m"] - HEIGHT[target] + GRASP_Z[target]
        result.update(ok=True, label=target, grasp_world_m=[*candidate["center_xy_m"], gz],
                      close_yaw_world_rad=0.)
        reason = "ok"
    else:
        reason = "ambiguous_target" if matches else "target_not_found"
    result["reason"] = reason
    if candidate:
        result.update(candidate)

    frame = rgb.copy()
    if basket:
        du, dv = (round(half*focal/origin[2]) for half in INNER)
        cv2.rectangle(frame, (w//2-du, h//2-dv), (w//2+du, h//2+dv), (255, 205, 72), 2)
    for item in found:
        px, py = (round(i) for i in item["center_px"])
        r = round(RADIUS[item["label"]]*focal/(origin[2]-floor_z-item["height_m"]))
        selected = item is candidate
        color = (110, 255, 171) if selected else (248, 241, 218)
        dark = (20, 30, 42)
        cv2.circle(frame, (px, py), r+3, dark, 4 if selected else 3, cv2.LINE_AA)
        cv2.circle(frame, (px, py), r+3, color, 2 if selected else 1, cv2.LINE_AA)
        if selected:
            cv2.drawMarker(frame, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 9, 1)
        title = f"{item['label']}  {item['height_m']*1000:.0f} mm"
        font = cv2.FONT_HERSHEY_SIMPLEX
        tw, th = cv2.getTextSize(title, font, .47, 1)[0]
        left, bottom = max(5, min(w-tw-5, px-tw//2)), max(46, py-r-14)
        cv2.rectangle(frame, (left-5, bottom-th-5), (left+tw+5, bottom+5), dark, -1)
        cv2.putText(frame, title, (left, bottom), font, .47, color, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (w, 29), (20, 30, 42), -1)
    cv2.putText(frame, f"{mode.upper()}   /   {target}   /   {reason}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (242, 245, 245), 1, cv2.LINE_AA)
    return result, frame
