"""One map shared by the MuJoCo ward and the 2-D planner. All coordinates in metres."""

import random

GOALS = {"BED_01": (3.86, 1.24), "BED_02": (3.86, -.91)}
BED_COLORS = {"BED_01": (.19, .72, .66, 1), "BED_02": (.39, .58, .96, 1)}
BOUNDS = (-.95, -1.85, 5.85, 2.25)


def layout(seed, blocked=False):
    """Known rectangles (xmin, ymin, xmax, ymax), drawn once before each round."""
    rng = random.Random(seed)
    left, bottom, right, top = BOUNDS
    objects = {
        "worktop": (-.58, .322, .58, .694),
        "ur_pedestal": (-.087, -.087, .087, .087),
        "wall_w": (left - .07, bottom, left, top),
        "wall_e": (right, bottom, right + .07, top),
        "wall_n": (left - .07, top, right + .07, top + .07),
        "wall_s": (left - .07, bottom - .07, right + .07, bottom),
    }
    for bed, (_, y) in GOALS.items():
        objects[bed] = (4.37, y - .38, 5.62, y + .38)
    for key, x, y, hx, hy in (
        ("cart", rng.uniform(1.86, 2.02), rng.uniform(-.01, .33), .22, .63),
        ("stand", rng.uniform(3.12, 3.20), .16 + rng.choice((-1, 1)) * rng.uniform(.87, 1.03), .19, .34),
    ):
        objects[key] = tuple(round(v, 4) for v in (x - hx, y - hy, x + hx, y + hy))
    if blocked:
        objects["barrier"] = (2.52, bottom, 2.62, top)
    return objects


def build_model(objects, radius):
    import mujoco
    from handoff_station import handoff_spec
    from locomotion import add_lateral_hips

    spec = handoff_spec()
    add_lateral_hips(spec)
    # Resolve the initial 20 mm drop against the tray within the same 2 mm
    # corner tolerance used during transport. Only this floor uses the firmer contact.
    floor = spec.geom("basket_floor")
    floor.priority = 1
    floor.solref = [.006, 1.]
    world = spec.worldbody
    spec.geom("floor").size = [7, 4, .05]
    world.add_light(name="ward_light", pos=[3.35, .2, 2.7], dir=[0, 0, -1],
                    cutoff=45., diffuse=[.39, .39, .39], specular=[.04, .04, .04], castshadow=False)
    world.add_camera(name="ward_top", pos=[2.45, .20, 7.5], fovy=41)
    # A fixed world-space offset follows the carrier without inheriting its gait or yaw.
    spec.body("carrier").add_camera(name="follow", pos=[-.58, -.86, 1.44],
                                    mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
                                    xyaxes=[.86, -.58, 0, .58, .86, .75], fovy=51)

    def box(name, pos, size, color, solid=True):
        world.add_geom(name="ward_" + name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
                       rgba=color, contype=int(solid), conaffinity=int(solid))

    steel, white = (.39, .48, .54, 1), (.91, .94, .94, 1)
    for name, (x0, y0, x1, y1) in objects.items():
        if name in ("worktop", "ur_pedestal"):
            continue  # already present in handoff_spec()
        x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        if name.startswith("wall_"):
            box(name, [x, y, .17], [w, h, .17], (.52, .64, .68, 1))
        elif name in GOALS:
            color = BED_COLORS[name]
            # Solid base and headboard. Bedding and floor paint are visual only.
            box(name, [x, y, .19], [w, h, .19], steel)
            box(name + "_head", [x1 - .023, y, .49], [.023, h, .14], color)
            box(name + "_pad", [x - .02, y, .424], [w - .04, h - .02, .044], white, False)
            box(name + "_cover", [x - .195, y, .474], [.37, h - .025, .012], color, False)
            box(name + "_pillow", [x + .36, y, .501], [.14, .24, .033], white, False)
            for i in range(int(name[-1])):
                box(name + "_mark" + str(i), [x - .35 + i * .09, y, .488],
                    [.023, .098, .002], white, False)
            gx, gy = GOALS[name]
            world.add_geom(name="ward_zone_" + name, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           pos=[gx, gy, .00045], size=[radius, .0004, 0],
                           rgba=[*color[:3], .52], contype=0, conaffinity=0)
        else:
            box(name, [x, y, .22], [w, h, .22], (.82, .38, .14, 1))
            box(name + "_lid", [x, y, .45], [w, h, .01], (.98, .68, .31, 1))
            for i, sign in enumerate((-1, 1)):
                box(name + "_stripe" + str(i), [x, y + sign * .68 * h, .462],
                    [w - .02, .027, .002], white, False)
    return spec.compile()
