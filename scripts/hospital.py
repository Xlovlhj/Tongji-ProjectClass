"""Geometry and known navigation map for the three-room Go1 hospital (metres)."""

import random


GOALS = {"BED_01": (11.50, 2.20), "BED_02": (11.50, -2.20)}
BOUNDS = (-2., -5., 14., 5.)
DOORS = {"pharmacy": (1.95, 0.), "BED_01": (10.05, 2.60), "BED_02": (10.05, -2.60)}
DOOR_WIDTH = 1.60


def layout(seed, blocked=False):
    """Return all solid footprints, including both sides of each door opening."""
    objects = {
        "worktop": (-.58, .322, .58, .694),
        "ur_pedestal": (-.087, -.087, .087, .087),
        "wall_rx_back": (-2.1, -2.2, -2., 2.2),
        "wall_rx_s": (-2., -2.2, 1.9, -2.1),
        "wall_rx_n": (-2., 2.1, 1.9, 2.2),
        "wall_entry_s": (1.9, -3.5, 2., -.8),
        "wall_entry_n": (1.9, .8, 2., 3.5),
        "wall_corridor_s": (2., -3.5, 7.9, -3.4),
        "wall_corridor_n": (2., 3.4, 7.9, 3.5),
        "wall_turn_1": (4., -3.4, 5., 1.2),
        "wall_turn_2": (7., -1.2, 8., 3.4),
        "wall_junction_s": (7.9, -5., 8., -3.5),
        "wall_junction_n": (7.9, 3.4, 8., 5.),
        "wall_s": (7.9, -5.1, 14.1, -5.),
        "wall_n": (7.9, 5., 14.1, 5.1),
        "wall_e": (14., -5., 14.1, 5.),
        "wall_rooms_s": (10., -5., 10.1, -3.4),
        "wall_rooms_mid": (10., -1.8, 10.1, 1.8),
        "wall_rooms_n": (10., 3.4, 10.1, 5.),
        "wall_divider": (10.1, -.05, 14., .05),
        "pharmacy_shelves": (-1.63, 1.72, 1.61, 2.09),
        "pharmacy_cabinet": (-1.97, -1.70, -1.58, 1.32),
        "pharmacy_counter": (-1.44, -2.06, .32, -1.62),
    }
    for bed, (_, y) in GOALS.items():
        objects[bed] = (12.16, y - .47, 13.96, y + .47)
        objects[bed + "_nightstand"] = (13.34, y + .60, 13.95, y + 1.15)
        objects[bed + "_drip"] = (13.20, y - 1.03, 13.66, y - .57)
        objects[bed + "_chair"] = (11.36, y + 1.25, 11.94, y + 1.85)

    # Each trolley parks against one of the walls at a bend. The 2.2 m gap
    # still leaves at least 1.6 m free for the dog, even with a cart present.
    rng = random.Random(seed)
    for key, x, sign in (("cart", 4.5, 1), ("stand", 7.5, -1)):
        cx = x + rng.uniform(-.22, .22)
        cy = sign * (rng.choice((1.49, 3.11)) + rng.uniform(-.04, .04))
        objects[key] = tuple(round(v, 4) for v in (cx - .38, cy - .23, cx + .38, cy + .23))
    if blocked:
        objects["barrier"] = (5.75, -3.4, 5.85, 3.4)
    return objects


WHITE = (.94, .96, .95)
METAL = (.48, .60, .64)
INK = (.13, .24, .30)
WOOD = (.76, .58, .39)
MINT = (.12, .57, .54)
PALETTE = {"pharmacy": MINT, "BED_01": (.06, .64, .63), "BED_02": (.28, .45, .83)}


def _texture(spec, name, rgb):
    """Attach a generated image in memory. No paths or writes in the renderer."""
    import cv2
    import mujoco as mj

    file = name + ".png"
    spec.assets[file] = cv2.imencode(".png", rgb[:, :, ::-1])[1].tobytes()
    spec.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, file=file)
    mat = spec.add_material(name=name, specular=.025, emission=.13, texuniform=False, texrepeat=[1, 1])
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = name
    return name


def _floor(spec, objects, radius):
    """Tile joints, coloured door thresholds, bed numbers and floor markings."""
    import cv2
    import numpy as np

    pixels = 100
    left, bottom, right, top = BOUNDS
    width, height = int((right-left)*pixels), int((top-bottom)*pixels)
    floor = spec.geom("floor")
    floor.pos[:2] = [(left+right)/2, (bottom+top)/2]
    floor.size[:2] = [(right-left)/2, (top-bottom)/2]
    image = np.full((height, width, 3), (176, 195, 198), np.uint8)

    def point(x, y):
        return round((x-left)*pixels), round((top-y)*pixels)

    def region(x0, y0, x1, y1, color):
        cv2.rectangle(image, point(x0, y0), point(x1, y1), color, -1)

    region(left, -2.1, 2, 2.1, (170, 186, 179))
    region(10, 0, 14, 5, (195, 214, 210))
    region(10, -5, 14, 0, (192, 207, 224))
    image[::50, :] -= 17
    image[:, ::50] -= 17
    for name, (x, y) in DOORS.items():
        paint = tuple(round(255*c) for c in PALETTE[name])
        for dx in (-.16, .16):
            region(x+dx-.018, y-.78, x+dx+.018, y+.78, paint)
        if name in GOALS:
            gx, gy = GOALS[name]
            cv2.circle(image, point(gx, gy), round(radius*pixels), paint, -1, cv2.LINE_AA)
            cv2.circle(image, point(gx, gy), round(radius*pixels)-4, (248, 248, 238), 2, cv2.LINE_AA)
            cv2.putText(image, name[-2:], point(10.84, gy-1.25), cv2.FONT_HERSHEY_DUPLEX,
                        2.5, paint, 6, cv2.LINE_AA)
    # Subtle contact shading is baked into the floor for stationary objects,
    # so the map and the wrist cameras don't need real-time shadow maps.
    mask = np.full((height, width), 255, np.uint8)
    for x0, y0, x1, y1 in objects.values():
        cv2.rectangle(mask, point(x0, y0), point(x1, y1), 0, -1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    image = (image * (1 - .28*np.exp(-distance / 9))[:, :, None]).astype(np.uint8)
    outside = (24, 42, 52)
    for sign in (-1, 1):
        region(left, sign*2.1, 1.95, sign*5, outside)
        region(1.95, sign*3.4, 8, sign*5, outside)
    # Prevent the texture sampler wrapping a lit ward edge into the dark surround.
    image[:2] = image[-2:] = outside
    image[:, :2] = image[:, -2:] = outside
    floor.material = _texture(spec, "hospital_tiles", image)


class _Furniture:
    """The planner uses conservative footprints for the physical furniture."""

    def __init__(self, spec):
        import mujoco as mj

        self.spec = spec
        self.world = spec.worldbody
        self.geom = mj.mjtGeom

    def box(self, x, y, z, w, h, d, color, *, solid=None):
        physical = int(solid is not None)
        self.world.add_geom(name="ward_" + solid if solid else "", type=self.geom.mjGEOM_BOX,
                            pos=[x, y, z], size=[w/2, h/2, d/2], rgba=[*color, 1],
                            contype=physical, conaffinity=physical)

    def cylinder(self, x, y, z, r, h, color, *, solid=None):
        physical = int(solid is not None)
        self.world.add_geom(name="ward_" + solid if solid else "",
                            type=self.geom.mjGEOM_CYLINDER, pos=[x, y, z], size=[r, h/2, 0],
                            rgba=[*color, 1], contype=physical, conaffinity=physical)

    def sign(self, text, x, y, z, width, height, color, *, facing_west=True):
        """Front-printed plates, either facing the corridor or above the drug shelf."""
        import cv2
        import numpy as np

        img = np.full((100, 400, 3), [round(255*c) for c in color], np.uint8)
        cv2.rectangle(img, (19, 41), (75, 59), (245, 250, 250), -1)
        cv2.rectangle(img, (38, 22), (56, 78), (245, 250, 250), -1)
        cv2.line(img, (91, 18), (91, 82), (182, 226, 229), 2)
        cv2.putText(img, text, (112, 68), cv2.FONT_HERSHEY_DUPLEX, 1.75 if len(text) < 8 else 1.55,
                    (255, 255, 255), 3, cv2.LINE_AA)
        material = _texture(self.spec, "sign_" + text.replace(" ", "_"), img)
        self.world.add_geom(type=self.geom.mjGEOM_PLANE, material=material, pos=[x, y, z],
                            size=[width/2, height/2, .05], contype=0, conaffinity=0,
                            xyaxes=[0, -1, 0, 0, 0, 1] if facing_west else [1, 0, 0, 0, 0, 1])

    def wall(self, name, x, y, w, h):
        self.box(x, y, 1., w, h, 2., (.83, .89, .90), solid=name)
        self.box(x, y, .39, w+.004, h+.004, .78, (.52, .70, .71))
        self.box(x, y, .785, w+.012, h+.012, .064, MINT)
        self.box(x, y, .058, w+.008, h+.008, .114, INK)
        self.box(x, y, 2.01, w, h, .022, (.34, .47, .52))

    def doors(self):
        # Open portals with no lintel crossing the tracking camera.
        for name, (x, y) in DOORS.items():
            color = PALETTE[name]
            for side in (-1, 1):
                self.box(x, y+side*(DOOR_WIDTH/2+.045), .995, .156, .09, 1.99, color)
            if name in GOALS:
                self.sign("WARD "+name[-2:], x-.06, y+1.46, 1.43, 1., .25, color)

    def room(self, name, x, y, w, h):
        color = PALETTE[name]
        self.box(x, y, .449, w, h, .145, METAL, solid=name)
        self.box(x, y, .58, w-.08, h-.06, .13, WHITE)
        self.box(x-.26, y, .654, 1.15, h-.05, .052, color)
        self.box(x+.27, y, .682, .075, h-.048, .012, WHITE)
        self.box(x+.58, y, .69, .35, .65, .09, (.94, .92, .85))
        self.sign("BED "+name[-2:], x-w/2-.003, y, .66, .70, .175, color)
        for i in (-1, 1):
            self.box(x+i*(w/2-.023), y, .65, .048, h+.002, .43, WHITE)
            self.box(x+i*(w/2-.024), y, .862, .05, h+.01, .042, color)
            self.box(x+.25, y+i*.46, .743, .77, .03, .02, METAL)
            self.box(x, y+i*.355, .20, 1.57, .047, .08, WHITE)
            for j in (-1, 1):
                self.box(x+.25+i*.36, y+j*.46, .637, .025, .03, .22, METAL)
                self.box(x+i*.75, y+j*.35, .25, .069, .069, .26, METAL)
                self.cylinder(x+i*.75, y+j*.35, .08, .068, .16, INK, solid=f"{name}_wheel_{i}_{j}")
        # A colour-coded room panel just above the visitor's chair.
        panel_y = 4.99 if y > 0 else -.06
        self.box(12.24, panel_y, 1.32, 1.52, .032, .43, WHITE)
        self.sign("ROOM "+name[-2:], 12.24, panel_y-.02, 1.32, 1.44, .36, color, facing_west=False)
        # A bedside monitor faces the visitor approaching from the door.
        self.box(13.91, y-.64, 1.15, .085, .47, .34, WHITE)
        self.box(13.86, y-.64, 1.15, .025, .42, .29, INK)
        for i, width in enumerate((.24, .30, .14)):
            self.box(13.845, y-.64, 1.06+i*.08, .012, width, .018, color)

    def equipment(self, name, x, y, w, h):
        if name.endswith("_drip"):
            self.box(x, y, .034, w, h, .068, METAL, solid=name)
            self.cylinder(x, y, .84, .017, 1.62, METAL, solid=name+"_pole")
            self.box(x, y, 1.64, .03, .37, .025, INK)
            self.box(x, y+.118, 1.51, .045, .122, .232, WHITE)
            self.box(x, y+.118, 1.46, .048, .128, .103, (.43, .81, .90))
            self.cylinder(x, y+.118, 1.34, .008, .114, METAL)
        elif name.endswith("_chair"):
            self.box(x, y, .414, w, h, .09, WOOD, solid=name)
            self.box(x, y, .479, w-.05, h-.05, .05, METAL)
            self.box(x, y+.262, .68, w, .07, .453, WOOD)
            for i in (-1, 1):
                for j in (-1, 1):
                    self.box(x+i*.23, y+j*.25, .19, .04, .04, .38, METAL, solid=f"{name}_leg_{i}_{j}")
        else:
            self.box(x, y, .34, w, h, .68, WHITE, solid=name)
            self.box(x, y, .696, w+.01, h+.01, .032, WOOD)
            for z in (.26, .53):
                self.box(x-w/2-.01, y, z, .02, h*.34, .025, INK)

    def cart(self, name, x, y, w, h):
        color = (.93, .43, .13) if name == "cart" else (.81, .33, .20)
        self.box(x, y, .45, w, h, .62, color, solid=name)
        self.box(x, y, .79, w, h, .06, WHITE)
        self.box(x-.06, y, .821, w*.59, h*.85, .01, color)
        self.box(x-.06, y, .832, .27, .08, .01, WHITE)
        self.box(x-.06, y, .832, .08, .27, .01, WHITE)
        self.box(x+.29, y, .837, .032, h*.89, .035, METAL)
        for i in (-1, 1):
            for j in (-1, 1):
                self.cylinder(x+i*.29, y+j*.17, .07, .059, .14, INK)
            for z in (.32, .53, .71):
                self.box(x, y+i*h/2, z, .28, .027, .025, WHITE)

    def pharmacy(self, name, x, y, w, h):
        if name == "pharmacy_shelves":
            self.box(x, y, .278, w, h, .556, (.75, .82, .80), solid=name)
            for i in range(6):
                px = x + (i-2.5)*w/6
                self.box(px, y-h/2, .282, w/6-.012, .024, .514, WHITE)
                if i < 2 or i > 4:
                    self.box(px, y-h/2-.021, .426, .14, .023, .021, METAL)
            self.box(x, y+.16, 1.12, w, .033, 1.16, (.30, .46, .48))
            for i in range(5):
                self.box(x-w/2+i*w/4, y, 1.12, .024, h, 1.16, WHITE)
            for row in range(4):
                z = .57 + row*.27
                self.box(x, y, z, w, h, .03, WHITE)
                for i in range(12):
                    px = x + (i-5.5)*w/12
                    level = .096 + ((7*i+row)%5)*.016
                    col = (WHITE, (.85, .89, .77), (.69, .79, .87), (.88, .79, .66))[(row+i//3)%4]
                    if (i+row) % 3 == 1:
                        self.cylinder(px, y-.064, z+.015+level/2, .052, level, col)
                        self.cylinder(px, y-.064, z+.027+level, .047, .024, MINT)
                    else:
                        self.box(px, y-.048, z+.015+level/2, .176, .171, level, col)
                        self.box(px, y-.136, z+.045, .172, .006, .025, MINT)
            self.box(x, y, 1.662, w, h, .26, (.14, .37, .42))
            self.sign("PHARMACY", x+w/12, y-h/2-.015, .282, 1.03, .258, MINT, facing_west=False)
        elif name == "pharmacy_cabinet":
            self.box(x, y, .805, w, h, 1.61, (.49, .64, .65), solid=name)
            for i in range(6):
                py = y-h/2 + (i+.5)*h/6
                self.box(x+w/2, py, .827, .036, h/6-.012, 1.52, WHITE)
                self.box(x+w/2+.02, py-.17, .80, .045, .032, .29, METAL)
        else:
            self.box(x, y, .409, w, h, .818, WHITE, solid=name)
            self.box(x, y, .837, w, h, .04, WOOD)


def add_hospital(spec, objects, radius):
    """Assemble into the same MjSpec as the pharmacy and the Unitree robot."""
    import mujoco as mj

    # The station fixes its model extent to 1.05 m. Keep the skybox beyond
    # the overhead camera without changing the wrist camera's near plane.
    spec.visual.map.zfar = 120
    spec.visual.map.fogstart = 50
    spec.visual.map.fogend = 100
    for sky in spec.textures:
        if sky.type == mj.mjtTexture.mjTEXTURE_SKYBOX:
            sky.rgb1 = sky.rgb2 = [.08, .14, .18]
    _floor(spec, objects, radius)
    world = spec.worldbody
    # These presentation changes do not alter the original robot files, the
    # calibrated cameras, or the arm and leg dynamics.
    if spec.material("go1_dark") is not None:
        spec.material("go1_dark").rgba = [.28, .30, .31, 1.]
    if spec.camera("overview") is not None and spec.body("overview_focus") is not None:
        spec.camera("overview").pos = [1.23, -1.44, .97]
        spec.body("overview_focus").pos = [.21, .17, .407]
    for i, x in enumerate((5.1, 11.9)):
        world.add_light(name=f"ward_light_{i}", pos=[x, 0, 5.1], dir=[0, 0, -1],
                        cutoff=46, diffuse=[.32, .32, .30], specular=[.06]*3, castshadow=False)
    world.add_camera(name="ward_top", pos=[6., 0, 40.], fovy=18.8)
    spec.body("go1_trunk").add_camera(
        name="follow", pos=[-.325, -.365, 1.46], mode=mj.mjtCamLight.mjCAMLIGHT_TRACK,
        xyaxes=[.82, -.57, 0, .57, .82, .40], fovy=58)
    # In the long middle aisle the west wall is clear for a lower side view.
    spec.body("go1_trunk").add_camera(
        name="aisle", pos=[-.755, -.43, .43], mode=mj.mjtCamLight.mjCAMLIGHT_TRACK,
        xyaxes=[.43, -.755, 0, .755, .43, 1.60], fovy=55)
    for name, (_, y) in GOALS.items():
        world.add_light(name=name.lower()+"_light", pos=[10.8, y-1.5, 1.92], dir=[.8, .8, -.65],
                        cutoff=65, diffuse=[.44, .43, .41], specular=[.09]*3, castshadow=False)
        world.add_camera(name=name.lower()+"_view", pos=[10.47, y-2.04, 1.28],
                         xyaxes=[.76, -.65, 0, .65, .76, 3.24], fovy=49)

    scene = _Furniture(spec)
    scene.doors()
    for name, (left, bottom, right, top) in objects.items():
        args = (name, (left+right)/2, (bottom+top)/2, right-left, top-bottom)
        if name.startswith("wall_") or name == "barrier":
            scene.wall(*args)
        elif name in GOALS:
            scene.room(*args)
        elif name.startswith("BED_"):
            scene.equipment(*args)
        elif name.startswith("pharmacy_"):
            scene.pharmacy(*args)
        elif name in ("cart", "stand"):
            scene.cart(*args)
        elif name not in ("worktop", "ur_pedestal"):
            raise ValueError(f"No hospital geometry for {name}")
