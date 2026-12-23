"""Qwen experiment fixtures only. Never import this module from the recognizer."""
import math
import mujoco as mj
import numpy as np

CAMERA = 'sorting_fixed'
EXTRAS = ('sample_jar', 'small_carton')


def install(spec, count):
    # A single fixed world camera on the far side of the bench.
    spec.worldbody.add_camera(name=CAMERA, pos=[0., 1.10, .64],
                              xyaxes=[-1., 0., 0., 0., -.30, .64], fovy=42.)
    for i, name in enumerate(EXTRAS[:count]):
        body = spec.worldbody.add_body(name=name, pos=[-.11+.22*i, .46, .301])
        body.add_freejoint(name=name+'_free')
        shape = mj.mjtGeom.mjGEOM_CYLINDER if not i else mj.mjtGeom.mjGEOM_BOX
        def part(suffix, z, size, rgb, mass):
            body.add_geom(name=name+suffix, type=shape, size=size, pos=[0,0,z],
                          rgba=[*rgb,1.], mass=mass, friction=[1.,.01,.001],
                          condim=4, solref=[.006,1.], solimp=[.95,.99,.001,.5,2])
        if not i:
            part('_body', .031, [.023,.031,0], [.68,.32,.13], .038)
            part('_lid', .067, [.0235,.005,0], [.97,.96,.94], .009)
        else:
            part('_body', .026, [.024,.019,.026], [.10,.32,.74], .03)
            part('_lid', .057, [.024,.019,.005], [.94,.94,.94], .008)


def shuffle(data, seed, count):
    """Only at reset, before settling. Mix all actors across the same lanes."""
    if not count:
        return
    rng = np.random.default_rng(seed+9331)
    bodies = ('box_red_joint','box_green_joint','box_blue_joint') + tuple(
        name+'_free' for name in EXTRAS[:count])
    for name, lane in zip(bodies, rng.permutation(np.linspace(-.222, .222, len(bodies)))):
        j = data.joint(name)
        yaw = rng.uniform(-math.pi/2, math.pi/2)
        j.qpos[:] = [lane+rng.uniform(-.008,.008), .46+rng.uniform(-.037,.037),
                     .301, math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        j.qvel[:] = 0.


class LiftAudit:
    """Read-only simulator evidence. Never controls picking, verification or dispatch."""
    def __init__(self, data, count):
        names = ['box_red','box_green','box_blue',*EXTRAS[:count]]
        self.initial = {name:data.body(name).xpos.copy() for name in names}
        self.rises = dict.fromkeys(names, 0.)
        self.travel = dict.fromkeys(names, 0.)

    def sample(self, data):
        for name, start in self.initial.items():
            p = data.body(name).xpos
            self.rises[name] = max(self.rises[name], float(p[2]-start[2]))
            self.travel[name] = max(self.travel[name], math.dist(p, start))

    def report(self):
        return dict(initial_xyz_m={n:p.tolist() for n,p in self.initial.items()},
                    max_rise_m=self.rises, max_displacement_m=self.travel,
                    lifted=[n for n,z in self.rises.items() if z>=.04])
