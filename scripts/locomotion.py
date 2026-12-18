"""Joint-driven trot for the project's free-body quadruped on level floors.

The geometry and replicated leg names belong to scene/handoff_carrier.xml.
The controller tracks body commands approximately. Use measured pose for path
following, particularly during turns, when the feet can slip.
"""

import math


LEGS = ("00", "10", "01", "11")
PERIOD = .24        # seconds per full stride
STANCE = .55        # fraction of each stride in ground support
STEP_HEIGHT = .012  # metres


def add_lateral_hips(spec):
    """Add a roll axis before the existing sagittal chain, only in the ward."""
    for leg in LEGS:
        joint = spec.joint("hip_hinge" + leg)
        joint.name = "hip_roll" + leg
        joint.axis = [1, 0, 0]
        spec.body("hip" + leg).add_joint(
            spec.find_default("leg_hinge"), name="hip_hinge" + leg)


L1, L2 = math.hypot(.046, .107), math.hypot(.046, .122)
HIP_ZERO = math.atan2(-.046, .107)
KNEE_ZERO = math.atan2(.046, .122) - HIP_ZERO


def _angles(x, y, height):
    """Foot centre in hip coordinates (+X forward, +Y left, height down)."""
    # After undoing the roll, solve the two-link sagittal chain by cosine law.
    fall = math.hypot(y, height)
    cos_k = (x*x + fall*fall - L1*L1 - L2*L2) / (2*L1*L2)
    knee = math.acos(max(-1., min(1., cos_k)))
    hip = math.atan2(x, fall) - math.atan2(L2*math.sin(knee), L1 + L2*cos_k)
    return math.atan2(y, height), HIP_ZERO - hip, KNEE_ZERO - knee


def _foot(phase, x0, y0, v, w, lift):
    # A planted toe travels backward relative to the body. In swing a cubic
    # returns it to the start with matching velocity, and sin² gives zero
    # vertical velocity at lift-off and touchdown.
    t = STANCE * .5 - phase
    height = .229
    if phase > STANCE:
        u = (phase - STANCE) / (1 - STANCE)
        t += u*u*(3 - 2*u)
        height -= lift * math.sin(math.pi*u)**2
    t *= PERIOD
    # Integrate constant forward speed and yaw over the stance arc of this hip.
    angle = w*t
    s, c1 = math.sin(angle), math.cos(angle) - 1
    x = c1*x0 - s*y0 + (v*s/w if abs(w) > 1e-6 else v*t)
    y = s*x0 + c1*y0 - (v*c1/w if abs(w) > 1e-6 else 0.)
    return _angles(x, y, height)


def _approach(current, goal, change):
    return current + min(change, max(-change, goal-current))


class Locomotion:
    """Call apply once before each mj_step after handoff, including braking."""

    def __init__(self, model, data):
        self.dt = model.opt.timestep
        self.data = data
        self.v = self.w = 0.
        self.phase = .05
        self.legs = []
        for leg in LEGS:
            x, y, _ = model.body("hip" + leg).pos
            offset = 0. if leg[0] == leg[1] else .5
            motors = []
            for prefix in ("hip_roll", "hip_hinge", "knee_hinge"):
                joint = model.joint(prefix + leg)
                idx = int(joint.dofadr[0])
                motors.append((idx, float(joint.stiffness[0])))
            self.legs.append((float(x), float(y), offset, motors))

    def apply(self, forward_mps, yaw_rate_rad_s):
        if not (math.isfinite(forward_mps) and math.isfinite(yaw_rate_rad_s)):
            raise ValueError("Expected finite forward speed and yaw rate")
        dt = self.dt
        self.v = _approach(self.v, max(0., min(.35, forward_mps)), dt * .8)
        self.w = _approach(self.w, max(-.85, min(.85, yaw_rate_rad_s)), dt * 2.)
        self.phase = (self.phase + dt / PERIOD) % 1.
        lift = STEP_HEIGHT * min(1., math.hypot(self.v, self.w * .14) / .10)
        effort = self.data.qfrc_applied
        for x, y, offset, motors in self.legs:
            angles = _foot((self.phase + offset) % 1., x, y, self.v, self.w, lift)
            # MuJoCo already applies -k*q_actual - d*qdot. Adding k*q_target
            # gives position servos on the twelve hinges only. All traction
            # comes from ground contact, and the trunk and cargo remain free.
            for (idx, k), q in zip(motors, angles):
                effort[idx] = k*q
