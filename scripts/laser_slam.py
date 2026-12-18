"""Planar Go1 odometry and point-to-line scan matching, in metres and radians."""

import math

import cv2
import mujoco as mj
import numpy as np


BEAMS = 360
SCAN_PERIOD = .1
MAX_RANGE = 6.
MOUNT_X = .22
MOUNT_Z = .205
RANGE_STD = .003
VELOCITY_STD = .015
GYRO_STD = .006
ANGLES = np.arange(BEAMS) * (math.tau / BEAMS)
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def add_sensors(spec):
    """Call after adding ward geometry. Preserve visibility and collision masks."""
    # Group 0 contains only solid hospital fixtures, excluding the robot,
    # the loading station, decorative trim and MuJoCo's infinite sign planes.
    for geom in spec.geoms:
        if geom.group == 0 and not (geom.name.startswith("ward_") and geom.contype
                                    and geom.type != mj.mjtGeom.mjGEOM_PLANE):
            geom.group = 1
    body = spec.body("go1_trunk")
    body.add_site(name="odom_sensor", pos=[0., 0., 0.], size=[.001]*3, rgba=[0]*4)
    body.add_site(name="laser_sensor", pos=[MOUNT_X, 0., MOUNT_Z], size=[.001]*3, rgba=[0]*4)
    for name, kind in (("local_speed", mj.mjtSensor.mjSENS_VELOCIMETER),
                       ("local_gyro", mj.mjtSensor.mjSENS_GYRO)):
        spec.add_sensor(name=name, type=kind, objtype=mj.mjtObj.mjOBJ_SITE, objname="odom_sensor")
    for z, radius, half, color in (
            (.115, .009, .075, [.14, .20, .23, 1]),
            (.19, .030, .009, [.12, .22, .25, 1]),
            (.205, .026, .006, [.02, .70, .73, 1]),
            (.216, .030, .005, [.14, .22, .26, 1])):
        body.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, group=1, pos=[MOUNT_X, 0., z],
                      size=[radius, half, 0.], rgba=color, mass=0., contype=0, conaffinity=0)


class _Sensors:
    """Simulation boundary. Only ray casting needs the actual sensor transform."""

    def __init__(self, model, seed):
        self.model = model
        self.laser = model.site("laser_sensor").id
        self.speed = int(model.sensor("local_speed").adr[0])
        self.gyro = int(model.sensor("local_gyro").adr[0])
        self.groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.rng = np.random.default_rng(seed)
        self.scale = 1. + self.rng.normal(0., .008)
        self.bias = self.rng.normal(0., .0015)

    def velocity(self, data):
        vx, vy = data.sensordata[self.speed:self.speed+2]
        w = data.sensordata[self.gyro+2]
        a, b, c = self.rng.standard_normal(3)
        return (vx*self.scale + a*VELOCITY_STD, vy*self.scale + b*VELOCITY_STD,
                w + self.bias + c*GYRO_STD)

    def scan(self, data):
        # Ideal levelled scan plane. The unit's heading rotates the simulated
        # rays only. The estimator receives no world transform or object IDs.
        mount = data.site_xmat[self.laser]
        rays = ANGLES + math.atan2(mount[3], mount[0])
        vectors = np.column_stack((np.cos(rays), np.sin(rays), np.zeros(BEAMS)))
        values = np.empty(BEAMS)
        mj.mj_multiRay(self.model, data, data.site_xpos[self.laser], vectors.ravel(),
                       self.groups, True, -1, np.empty(BEAMS, np.int32), values,
                       None, BEAMS, MAX_RANGE)
        hits = (values >= 0.) & (values <= MAX_RANGE)
        values += self.rng.normal(0., RANGE_STD, BEAMS)
        return np.where(hits, values.clip(0., MAX_RANGE), MAX_RANGE), hits


def _advance(pose, velocity, dt):
    x, y, yaw = pose
    vx, vy, w = velocity
    mid = yaw + .5*w*dt
    c, s = math.cos(mid), math.sin(mid)
    return (float(x + (c*vx-s*vy)*dt), float(y + (s*vx+c*vy)*dt),
            math.remainder(yaw + w*dt, math.tau))


def _rotate(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]])


class LaserSlam:
    """Estimate the trunk pose using local odometry and accumulated scan surfaces."""

    def __init__(self, model, seed, initial_pose):
        self.sensors = _Sensors(model, seed)
        self.pose = self.odom_pose = tuple(map(float, initial_pose))
        self.matched = False
        self.keyframe = None
        self.points = self.normals = np.empty((0, 2))

    @property
    def origin(self):
        x, y, yaw = self.pose
        return x + MOUNT_X*math.cos(yaw), y + MOUNT_X*math.sin(yaw)

    def predict(self, data, dt):
        measurement = self.sensors.velocity(data)
        self.pose = _advance(self.pose, measurement, dt)
        self.odom_pose = _advance(self.odom_pose, measurement, dt)

    def scan(self, data, *, disabled=False):
        if disabled:
            self.matched = False
            return ANGLES.copy(), np.zeros(BEAMS), np.zeros(BEAMS, bool)
        ranges, hits = self.sensors.scan(data)
        points = ranges[:, None] * DIRECTIONS
        points[:, 0] += MOUNT_X
        self.matched = self.keyframe is not None and self._match(points[hits])
        if self.keyframe is None or (self.matched and (
                math.dist(self.pose[:2], self.keyframe[:2]) > .20
                or abs(math.remainder(self.pose[2]-self.keyframe[2], math.tau)) > .20)):
            self._insert(points, hits)
        return ANGLES.copy(), ranges, hits

    def _insert(self, points, hits):
        # Estimate a tangent from adjacent returns. Reject depth jumps, then
        # keep the earliest observation in each 3 cm cell of the running map.
        left = np.roll(points, 1, axis=0)
        right = np.roll(points, -1, axis=0)
        tangent = right - left
        length = np.linalg.norm(tangent, axis=1)
        valid = (hits & np.roll(hits, 1) & np.roll(hits, -1) & (length > .025)
                 & (length < .35) & (np.linalg.norm(left+right-2*points, axis=1) < .025))
        if valid.sum() < 24:
            return
        normal = tangent[valid, ::-1] * [-1., 1.] / length[valid, None]
        xy = _rotate(points[valid], self.pose[2]) + self.pose[:2]
        all_points = np.vstack((self.points, xy))
        _, keep = np.unique(np.floor(all_points / .03), axis=0, return_index=True)
        self.points = all_points[keep]
        self.normals = np.vstack((self.normals, _rotate(normal, self.pose[2])))[keep]
        self.tree = cv2.flann_Index(self.points.astype(np.float32), dict(algorithm=4))
        self.keyframe = self.pose

    def _match(self, points):
        """Robust point-to-line ICP. Commit only a small, well-constrained correction."""
        if len(points) < 24:
            return False
        p = np.array(self.pose)
        for _ in range(5):
            q = _rotate(points, p[2])
            world = q + p[:2]
            idx, d2 = self.tree.knnSearch(world.astype(np.float32), 1)
            idx = idx.ravel()
            normals = self.normals[idx]
            residual = ((world-self.points[idx]) * normals).sum(axis=1)
            good = (d2.ravel() < .12**2) & (abs(residual) < .08)
            if good.sum() < max(24, .25*len(points)):
                return False
            nx, ny = normals[good].T
            dx, dy = q[good].T
            jac = np.column_stack((nx, ny, dx*ny - dy*nx))
            err = residual[good]
            weight = 1. / np.sqrt(1. + (err/.012)**2)
            step, _, _, singular = np.linalg.lstsq(jac*weight[:, None], -err*weight, rcond=None)
            if singular[-1] < .08*singular[0]:
                return False
            p += step
            if np.linalg.norm(step) < .0001:
                break
        if math.dist(p[:2], self.pose[:2]) > .10 or abs(p[2] - self.pose[2]) > .06:
            return False
        self.pose = float(p[0]), float(p[1]), math.remainder(p[2], math.tau)
        return True
