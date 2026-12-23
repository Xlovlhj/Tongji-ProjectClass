"""Sensor housings for display scenes, aligned to the actual optical poses.

These MjvGeom objects have no mass or collision and never enter sensor renders.
Existing wrist and cargo housings are reused. Presentation cameras stay hidden
unless show_all is explicitly enabled. No model/data is mutated.
"""
import mujoco as mj
import numpy as np


SENSORS = {
    "pharmacy_camera": "Table depth",
    "dock_camera": "Dock RGB-D",
    "wrist_camera": "Qwen pickup / tray RGB-D",
    "basket_camera": "Cargo RGB-D",
}
SHORT_NAMES = dict(pharmacy_camera="TABLE", sorting_fixed="REFERENCE", dock_camera="DOCK",
                   wrist_camera="WRIST", basket_camera="CARGO", overview="OVERVIEW",
                   mount_detail="DETAIL", ward_top="MAP", follow="FOLLOW", aisle="AISLE",
                   go1_tracking="TRACK", bed_01_view="BED 1", bed_02_view="BED 2")
TEAL = (.08, .62, .60, 1.)
ORANGE = (.95, .48, .12, 1.)
DARK = (.065, .10, .13, 1.)
METAL = (.48, .59, .63, 1.)
GLASS = (.035, .18, .28, 1.)
IDENTITY = np.eye(3)


class CameraModels:
    def __init__(self, model, *, show_all=False):
        self.model = model
        self.show_all = show_all
        self.names = [model.camera(i).name for i in range(model.ncam)]
        self.visible_names = [name for name in self.names if show_all or name in SENSORS]
        self.physical_housings = {
            name for name, geom in (("wrist_camera", "camera_shell"),
                                    ("basket_camera", "cargo_camera_shell"))
            if name in self.names and mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom) >= 0}

    def inventory(self, data):
        return [dict(index=i+1, name=name, role="sensor" if name in SENSORS else "view",
                     purpose=SENSORS.get(name, "Presentation view"),
                     mode=mj.mjtCamLight(int(self.model.cam_mode[i])).name,
                     parent=self.model.body(int(self.model.cam_bodyid[i])).name,
                     position_world_m=data.cam_xpos[i].tolist(),
                     rotation_world=data.cam_xmat[i].reshape(3, 3).tolist(),
                     fovy_deg=float(self.model.cam_fovy[i]),
                     housing_visible=name in self.visible_names,
                     existing_physical_housing=name in self.physical_housings)
                for i, name in enumerate(self.names)]

    def append(self, scene, data, exclude=None, labels=True):
        """Append visible housings, returning name -> shell (or physical housing label)."""
        parts, shells = [], {}

        def solid(kind, size, position, rotation, rgba, label=""):
            parts.append((kind, size, np.asarray(position), np.asarray(rotation), rgba, label, None))
            return len(parts)-1

        def rod(a, b, radius=.008):
            parts.append((mj.mjtGeom.mjGEOM_CAPSULE, [radius, 0, 0], np.zeros(3),
                          IDENTITY, METAL, "", (np.asarray(a), np.asarray(b), radius)))

        for i, name in enumerate(self.names):
            if name == exclude or name not in self.visible_names:
                continue
            p, rotation = data.cam_xpos[i], data.cam_xmat[i].reshape(3, 3)
            color = TEAL if name in SENSORS else ORANGE
            caption = f"{i+1:02d} {SHORT_NAMES.get(name, name)}" if labels else ""

            def point(local):
                return p + rotation @ local

            if name in self.physical_housings:
                shells[name] = solid(mj.mjtGeom.mjGEOM_LABEL, [0, 0, 0],
                                     point([.03, .045, .035]), IDENTITY, TEAL,
                                     caption)
                continue
            shells[name] = solid(mj.mjtGeom.mjGEOM_BOX, [.043, .029, .026],
                                 point([0, 0, .048]), rotation, color)
            solid(mj.mjtGeom.mjGEOM_BOX, [.044, .030, .003], point([0, 0, .022]), rotation, DARK)
            solid(mj.mjtGeom.mjGEOM_CYLINDER, [.020, .010, 0], point([0, 0, .012]), rotation, DARK)
            solid(mj.mjtGeom.mjGEOM_CYLINDER, [.0155, .0015, 0], point([0, 0, .002]), rotation, METAL)
            solid(mj.mjtGeom.mjGEOM_CYLINDER, [.013, .001, 0], point([0, 0, .001]), rotation, GLASS)
            solid(mj.mjtGeom.mjGEOM_SPHERE, [.003, 0, 0], point([.032, .018, .018]), rotation,
                  (.45, 1., .60, 1.) if name in SENSORS else (1., .87, .40, 1.))
            for y in (-.014, 0., .014):
                solid(mj.mjtGeom.mjGEOM_BOX, [.033, .002, .002], point([0, y, .076]), rotation, DARK)
            # Presentation-camera mounts appear only when explicitly requested.
            rod(point([0, -.029, .052]), point([0, -.055, .052]), .006)
            solid(mj.mjtGeom.mjGEOM_BOX, [.028, .004, .020], point([0, -.059, .052]), rotation, METAL)

            if name in ("pharmacy_camera", "dock_camera", "sorting_fixed"):
                base = {"pharmacy_camera": [-.43, .80, .02],
                        "dock_camera": [.95, -.30, .02],
                        "sorting_fixed": [0., 1.17, .02]}[name]
                upper = np.array(base)
                upper[2] = point([0, 0, .09])[2] + .025
                solid(mj.mjtGeom.mjGEOM_BOX, [.09, .075, .012], base, IDENTITY, DARK)
                rod(base, upper)
                rod(upper, point([0, 0, .09]))
                rod(point([0, 0, .09]), point([0, 0, .075]), .006)
            if labels:
                solid(mj.mjtGeom.mjGEOM_LABEL, [0, 0, 0], point([0, .065, .05]),
                      IDENTITY, color, caption)

        start = scene.ngeom
        if start + len(parts) > scene.maxgeom:
            raise ValueError("场景几何容量不足，无法显示全部相机外观")
        for offset, (kind, size, pos, axes, rgba, label, connector) in enumerate(parts):
            geom = scene.geoms[start+offset]
            mj.mjv_initGeom(geom, kind, np.asarray(size, dtype=float), pos, axes.ravel(), np.array(rgba))
            geom.category = mj.mjtCatBit.mjCAT_DECOR
            geom.objtype = mj.mjtObj.mjOBJ_UNKNOWN
            geom.objid = -1
            geom.specular, geom.shininess = .28, .45
            geom.label = label
            if connector:
                a, b, radius = connector
                mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scene.ngeom = start + len(parts)
        return {name: start+index for name, index in shells.items()}
