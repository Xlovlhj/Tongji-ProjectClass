"""Assembly for the Go1 pharmacy. SI units. Existing free joints only set at reset."""
import math

import cv2
import mujoco
import numpy as np

import go1
import station
import tray_vision as tv
from carrier_mount import add_basket_support, add_carrier_sensors

DOCK = (.54, .02)
INNER = (.111, .086)
RIM = .064
BOX = mujoco.mjtGeom.mjGEOM_BOX
ROUND = mujoco.mjtGeom.mjGEOM_CYLINDER
DEEP = [.08, .23, .29, 1]
TEAL = [.10, .53, .52, 1]
WHITE = [.98, .98, .98, 1]
INK = [.008, .009, .011, 1]
PAINT = dict(mass=0., contype=0, conaffinity=0)


def _markers(tray):
    # Solid white tabs, with a black pattern painted on their upper surfaces.
    cell = tv.TAG_SIZE / 6
    for code, (x, y) in tv.TAG_CENTERS.items():
        tray.add_geom(name=f"tag_plate_{code}", type=BOX, pos=[x, y, tv.TAG_Z-.0021],
                      size=[4*cell, 4*cell, .002], rgba=WHITE, mass=.006)
        grid = cv2.aruco.generateImageMarker(tv.DICTIONARY, code, 6)
        for row, values in enumerate(grid):
            edges = np.flatnonzero(np.diff(np.r_[0, values == 0, 0])).reshape(-1, 2)
            for start, end in edges:
                center = [x+((start+end)/2-3)*cell, y+(2.5-row)*cell, tv.TAG_Z-.00005]
                tray.add_geom(name=f"ink_{code}_{row}_{start}", type=BOX, pos=center,
                              size=[(end-start)*cell/2, cell/2, .00005], rgba=INK, **PAINT)


def add_tray(trunk, offset=(0., 0., 0.), yaw=0.):
    tray = trunk.add_body(name="basket", pos=np.array([0, 0, .105]) + offset,
                          quat=[math.cos(yaw/2), 0, 0, math.sin(yaw/2)])
    tray.add_geom(name="rack", type=BOX, size=[.097, .061, .011], pos=[0, 0, -.020],
                  mass=.075, rgba=DEEP)
    add_basket_support(tray)
    tray.add_geom(name="basket_floor", type=BOX, pos=[0, 0, -.005], size=[.119, .094, .005],
                  mass=.134, rgba=[.58, .75, .76, 1], friction=[1.3, .008, .001],
                  priority=2, solref=[.006, 1.], condim=4)
    for i, sign in enumerate((-1, 1)):
        for axis in (0, 1):
            pos = [0., 0., RIM/2]
            pos[axis] = sign*(INNER[axis]+.004)
            half = [.111, .094, RIM/2]
            half[axis] = .004
            tray.add_geom(name=f"rim_{axis}_{i}", type=BOX, pos=pos, size=half, rgba=DEEP, mass=.029)
            tray.add_geom(type=BOX, pos=[*pos[:2], RIM-.004],
                          size=[*half[:2], .0041], rgba=TEAL, **PAINT)
    # Low cradle leaves the fingers clear. No attachment to the free bottle.
    for i in range(12):
        a = i * math.pi/6
        tray.add_geom(name=f"seat_{i}", type=BOX, pos=[.037*math.cos(a), .037*math.sin(a), .006],
                      quat=[math.cos(a/2), 0, 0, math.sin(a/2)], size=[.003, .0096, .006],
                      mass=.002, rgba=TEAL, solref=[.008, 1.])
    _markers(tray)
    # The parent Go1 class has a 1 mm contact envelope for the legs.
    for geom in tray.geoms:
        geom.margin = 0.


def add_cameras(spec):
    spec.worldbody.add_camera(name=tv.FIXED, pos=tv.FIXED_ORIGIN, fovy=tv.FOVY[tv.FIXED])
    # Fixed child of the gripper. Its mass contributes to the UR's dynamics.
    mount = spec.body("grip_base").add_body(name="wrist_sensor")
    eye = spec.site("grip_pinch").pos + tv.WRIST_OFFSET
    mount.add_camera(name=tv.WRIST, pos=eye, xyaxes=[1, 0, 0, 0, -1, 0], fovy=tv.FOVY[tv.WRIST])
    mount.add_geom(name="camera_bracket", type=BOX, size=[.042, .009, .005],
                   pos=[.047, 0, .015], rgba=DEEP, mass=.012)
    mount.add_geom(name="camera_shell", type=BOX, size=[.018, .024, .014],
                   pos=eye-[0, 0, .022], rgba=TEAL, mass=.030)
    mount.add_geom(name="camera_lens", type=ROUND, size=[.011, .0035, 0.],
                   pos=eye-[0, 0, .005], rgba=DEEP, mass=.004)
    mount.add_geom(type=ROUND, size=[.008, .0006, 0.], pos=eye-[0, 0, .0015],
                   rgba=[.11, .23, .34, 1], **PAINT)
    # External close-up for inspection only. It never enters the controller.
    position = np.array([.32, -.18, .17])
    front = position - [.046, 0., .078]
    right = np.cross([0., 0., -1.], front)
    mount.add_camera(name="mount_detail", pos=position, xyaxes=[*right, *np.cross(front, right)], fovy=39)


def build_spec(offset=(0., 0., 0.), yaw=0., *, fixture="normal"):
    spec = station.workstation_spec("pharmacy_bench.xml")
    table = spec.geom("worktop")
    table.pos[1], table.size[1] = .508, .186
    for name in ("bench_leg_sw", "bench_leg_se"):
        spec.geom(name).pos[1] = .37
    spec.worldbody.add_geom(name="ur_pedestal", type=ROUND, pos=[0, 0, .15],
                            size=[.087, .15, 0], rgba=[.27, .31, .33, 1])
    for y in (-.22, .22):
        spec.worldbody.add_geom(type=BOX, pos=[DOCK[0], DOCK[1]+y, .0004],
                                size=[.38, .008, .0004], rgba=[.86,.65,.25,1], **PAINT)
    spec.camera("overview").pos = [1.09, -1.3, 1.03]
    spec.body("overview_focus").pos = [.15, .18, .43]
    # Fixed keep-out volume above the departure lane. Its position does not
    # depend on the estimated or simulated tray pose.
    spec.worldbody.add_geom(name="departure_envelope", type=BOX,
                            pos=[.75, .02, .421], size=[.495, .223, .41],
                            rgba=[0, 0, 0, 0], group=5, **PAINT)
    import bottles
    for color in station.COLORS:
        spec.delete(spec.body(f"box_{color}"))
    bottles.add_bottles(spec)
    trunk = go1.add_go1(spec, DOCK)
    add_tray(trunk, offset, yaw)
    add_carrier_sensors(trunk)
    add_cameras(spec)
    if fixture == "markers-hidden":
        for geom in spec.body("basket").geoms:
            if geom.name.startswith("ink_"):
                geom.rgba = WHITE
    if fixture == "wrist-covered":
        eye = spec.site("grip_pinch").pos + tv.WRIST_OFFSET
        spec.body("grip_base").add_geom(type=BOX, pos=eye+[0, 0, .029],
                                        size=[.035, .035, .002], rgba=INK, **PAINT)
    return spec


def reset(model, seed, *, not_docked=False, distractors=0):
    import bottles
    data = mujoco.MjData(model)
    for name, value in zip(station.ARM_AXES, (0., -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0.)):
        data.joint(name+"_joint").qpos[0] = value
        data.actuator(name).ctrl[0] = value
    go1.init_pose(model, data)
    if not_docked:
        data.joint("go1_free").qpos[0] += .09
    bottles.reset_bottles(model, data, seed)
    if distractors:
        from sorting_scene import shuffle
        shuffle(data, seed, distractors)
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=200)
    mujoco.mj_forward(model, data)
    return data


def dock_sample(model, data):
    trunk = data.body("go1_trunk")
    rot = trunk.xmat.reshape(3, 3)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    tilt = math.acos(float(np.clip(rot[2, 2], -1, 1)))
    speed = data.joint("go1_free").qvel
    angular, linear = math.hypot(*speed[3:]), math.hypot(*speed[:3])
    xy_error = math.dist(trunk.xpos[:2], DOCK)
    floor = model.geom("floor").id
    feet = go1.foot_ids(model)
    support = set()
    force = np.empty(6)
    for i, pair in enumerate(data.contact.geom):
        if floor in pair and data.contact.efc_address[i] >= 0:
            foot = pair[0] if pair[1] == floor else pair[1]
            if foot in feet:
                mujoco.mj_contactForce(model, data, i, force)
                if force[0] > .1:
                    support.add(int(foot))
    return dict(docked=xy_error <= .018 and abs(yaw) <= math.radians(4)
                and tilt <= math.radians(4) and linear <= .025 and angular <= .08
                and len(support) == 4, xy_error_m=xy_error, yaw_error_rad=abs(yaw),
                roll_pitch_rad=tilt, linear_speed_m_s=linear, angular_speed_rad_s=angular,
                supported_feet=len(support), carrier_world_xyz_m=trunk.xpos.tolist(), stamp_s=float(data.time))
