"""Two independent Go1s, one pharmacy and two physical ward arms on one clock."""
import base64
import csv
import json
import math

import cv2
import mujoco as mj
import numpy as np

import bedside
import bottles
import cargo_vision
import dispensary
import fleet_dog
import go1_policy
import hospital
import laser_slam
import station
import visual_loading
from arm_control import MotionFailure
from fleet_routes import EXIT, HOLD, HOMES, TURN, Traffic, forecast_gap, routes
from handoff import HandoffGate
from handoff_station import arm_clearance
from hospital_nav import WAYPOINT_RADIUS
from run_pick_place import new_run_directory, save_rgb

MEDICINE = {"blue": "滴眼液瓶", "red": "片剂瓶", "green": "糖浆瓶"}
PHASE = {"idle": "待命", "queued": "已接单", "docking": "进站", "loading": "装药",
         "outbound": "配送中", "unloading": "床边卸药", "returning": "返航中", "error": "已停止"}
ARM_STAGE = {"pregrasp": "靠近药瓶", "descend": "下探夹爪", "close": "闭合夹爪",
             "scan_basket": "腕部扫描", "locate_bottle": "定位背筐药瓶", "approach": "下探夹爪",
             "transfer": "移出背筐", "park": "机械臂归位", "verify_cabinet": "复核柜面药瓶",
             "test_lift": "试提药瓶", "verify_lift": "核验双侧夹持", "raise": "提起药瓶",
             "wrist_inspection": "腕部相机定位背筐", "wrist_measurement": "复核背筐位置",
             "carry": "移动药瓶", "lower": "平稳下放", "release": "松开夹爪",
             "retreat": "夹爪撤离", "clear_basket": "退出交接范围", "park_arm": "机械臂归位"}
PROOF = {"pickup": "pickup.png", "basket": "basket.png",
         "tray": "bedside_tray.png", "cabinet": "bedside_cabinet.png"}


def build(seed):
    spec = dispensary.build_spec()
    fleet_dog.add_second_dog(spec, HOMES["B"][:2], HOMES["B"][2])
    bedside.install(spec)
    hospital.add_hospital(spec, hospital.layout(seed), .22)
    laser_slam.add_sensors(spec)
    for p, color in (("", [.03,.61,.48,1]), ("b_", [.13,.39,.96,1])):
        for i in range(4):
            spec.geom(f"{p}rim_{i//2}_{i%2}").rgba = color
        spec.geom(p+"cargo_camera_shell").rgba = color
    model = spec.compile()
    data = mj.MjData(model)
    for joint, angle in zip(station.ARM_AXES, (0., -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0.)):
        data.joint(joint+"_joint").qpos[0] = angle
        data.actuator(joint).ctrl[0] = angle
    for name, pose in HOMES.items():
        fleet_dog.set_pose(model, data, name, *pose)
    bedside.reset(model, data)
    bottles.reset_bottles(model, data, seed)
    mj.mj_forward(model, data)
    return model, data


class Cameras:
    """RGB-D frames for control and a separate, lower resolution display."""
    def __init__(self, model, data, stack):
        self.data = data
        self.renderer = stack.enter_context(mj.Renderer(model, height=480, width=640, max_geom=2200))
        self.viewer = stack.enter_context(mj.Renderer(model, height=300, width=400, max_geom=2200))

    def render(self, name):
        self.renderer.update_scene(self.data, camera=name)
        return self.renderer.render()

    def display(self, unit):
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        x, y, _ = unit.dog.odom_pose
        if unit.phase == "loading":
            cam.lookat[:] = (.24, .2, .46)
            cam.distance, cam.azimuth, cam.elevation = 1.96, 123, -37
        elif x > 10.65 and unit.bed:
            bx, by = hospital.GOALS[unit.bed]
            cam.lookat[:] = (bx+.41, by-.35, .6)
            cam.distance, cam.azimuth, cam.elevation = 2.6, 45, -33
        else:
            cam.lookat[:] = (x,y,.22)
            cam.distance, cam.azimuth, cam.elevation = 2.05, 90, -76
        self.viewer.update_scene(self.data, camera=cam)
        frame = self.viewer.render()
        ok, buf = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise MotionFailure("JPEG_ERROR")
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


class Unit:
    def __init__(self, world, name, net):
        self.w, self.name = world, name
        self.dog = fleet_dog.FleetDog(world.model, world.data, name, net)
        self.dog.odometry(HOMES[name])
        self.last_pose = HOMES[name]
        self.phase, self.reason = "idle", "在装填区等待你的指令"
        self.bed = self.target = self.task = None
        self.route = []
        self.trail = []
        self.folder = None
        self.completed = 0
        self.serial = 0
        self.order = {}

    def public(self):
        x,y,yaw = self.dog.odom_pose
        proof = {}
        if self.folder:
            for key, name in PROOF.items():
                frame = self.folder / name
                if frame.is_file():
                    # Images are immutable after the final verification exposure.
                    proof[key] = f"/fleet/proof/{self.w.out.name}/{self.folder.name}/{name}?v={frame.stat().st_mtime_ns}"
        return dict(phase=self.phase, label=PHASE[self.phase], reason=self.reason,
                    ready=self.phase == "idle", completed=self.completed, x=x, y=y,
                    yaw=yaw, speed=self.dog.speed, target=self.target, bed=self.bed,
                    route=list(self.route), trail=self.trail.copy(), proof=proof,
                    proof_target=self.order.get("target"), proof_bed=self.order.get("bed"))

    def motion(self, dt):
        """Use a full observation interval to reduce the effect of footfall."""
        x, y, yaw = self.dog.odom_pose
        px, py, ph = self.last_pose
        self.last_pose = x, y, yaw
        return x, y, yaw, (x-px)/dt, (y-py)/dt, math.remainder(yaw-ph, math.tau)/dt

    def change(self, phase, reason):
        self.phase, self.reason = phase, reason
        self.w.event(self.name, reason)

    def accept(self, target, bed):
        self.bed, self.target = bed, target
        self.serial = len(self.w.orders)+1
        self.folder = self.w.out / f"{self.serial:02}_{self.name}_{target}_{bed}"
        self.folder.mkdir()
        self.trail = [self.dog.odom_pose[:2]]
        self.order = dict(dog=self.name, target=target, bed=bed, requested_s=self.w.now,
                          checks=[], delivered=False, returned=False)
        self.w.orders.append(self.order)
        self.task = self.perform()
        self.change("queued", f"已接单 · {MEDICINE[target]}送到 {int(bed[-1])} 号床")

    def move(self, point, *, yaw=None, reverse=False, precise=False, via=()):
        """Carry the gait across bends within a reservation. Stop at its end."""
        for index, target in enumerate((*via, point)):
            final = index == len(via)
            self.dog.goto(*target, yaw=yaw if final else None, reverse=reverse,
                          precise=final and precise)
            deadline = self.w.now + 20 + 8*math.dist(self.dog.odom_pose[:2], target)
            while not self.dog.done:
                # Match the single-dog follower's acceptance radius. Set the
                # next goal in this control tick, without a stop or a new policy.
                if (not final and not self.dog.paused
                        and math.dist(self.dog.odom_pose[:2], target) <= WAYPOINT_RADIUS):
                    break
                if self.w.now > deadline:
                    raise MotionFailure(f"{self.name} 号未能到达路径点 {target}")
                yield
            if self.route:
                self.route.pop(0)

    def cargo(self, save=None):
        camera = self.dog.prefix + "basket_camera"
        rgb, depth = visual_loading.capture(self.w.cameras.renderer, self.w.data, camera)
        obs, marked = cargo_vision.observe(rgb, depth, self.target,
                                          fovy=float(self.w.model.camera(camera).fovy[0]))
        obs.update(round_id=self.folder.name, stamp_s=self.w.now)
        self.order["checks"].append(dict(t=self.w.now, ok=obs["ok"], reason=obs["reason"]))
        if save:
            save_rgb(self.folder/(save+".png"), marked)
        return obs

    def docked(self):
        x,y,yaw = self.dog.odom_pose
        if (math.dist((x,y), dispensary.DOCK) > .035 or abs(yaw) > .075
                or self.dog.speed > .025 or self.dog.omega > .08):
            return False
        support = set()
        for pair, addr in zip(self.w.data.contact.geom, self.w.data.contact.efc_address):
            if addr >= 0 and self.w.floor in pair:
                support.update(self.dog.feet.intersection(pair))
        return len(support) == 4

    def load(self):
        """Keep the existing physical pharmacy controller and its visual interlocks."""
        w = self.w
        obs, marked = visual_loading.inspect(w.model, w.data, w.cameras.renderer, self.target, "pickup")
        save_rgb(self.folder/"pickup.png", marked)
        self.order["pickup"] = obs
        if not obs["ok"]:
            raise MotionFailure("药台识别失败 · "+obs["reason"])

        def monitor(stage, model, data):
            self.reason = "药房机械臂 · " + ARM_STAGE.get(stage, "抓取药瓶")
            w.after_step()
            self.gate.update(w.now, dock_ok=self.docked(), arm_status="running")
            if self.gate.state != "LOADING":
                raise MotionFailure(self.gate.failure_reason or "交接中断")
            # Arm.tick just advanced the shared clock. Update all other controllers
            # before the next tick, including any bedside arm already in motion.
            w.control(skip=self)

        info = visual_loading.load(w.model, w.data, w.cameras, self.folder, self.order,
                                   obs, monitor, "normal", lambda name, view: None)
        if not info["success"]:
            raise MotionFailure(info["failure_reason"] or "装药失败")
        self.reason = "复核背筐与机械臂净空"

    def perform(self):
        w, traffic = self.w, self.w.traffic
        path = w.paths[self.bed]
        while not traffic.dock(self.name, self.bed):
            self.reason = "等待该床位释放" if self.bed in traffic.rooms else "等待装填区空闲"
            yield
        self.change("docking", "前往药房交接位")
        self.route = [TURN, dispensary.DOCK]
        yield from self.move(TURN, yaw=0., precise=True)
        yield from self.move(dispensary.DOCK, yaw=0., reverse=True, precise=True)
        self.gate = HandoffGate(self.folder.name, self.target, self.bed)
        while self.gate.state == "WAIT_DOCK":
            self.gate.update(w.now, dock_ok=self.docked())
            yield
        if self.gate.state != "LOADING":
            raise MotionFailure(self.gate.failure_reason)
        self.change("loading", "已停稳，药房机械臂开始装药")
        w.loader = self
        yield
        next_check = w.now
        while self.gate.state in ("LOADING","VERIFY"):
            obs = None
            if w.now+1e-8 >= next_check:
                obs = self.cargo("basket")
                next_check += .10
            self.gate.update(w.now, dock_ok=self.docked(), arm_status="done",
                             arm_clear=arm_clearance(w.model,w.data)["clear"], observation=obs)
            yield
        self.order["gate"] = self.gate.receipt()
        if self.gate.state != "RELEASED":
            raise MotionFailure(self.gate.failure_reason)
        self.order["released_s"] = w.now
        self.change("outbound", "验货通过，驶向 S 弯入口")
        self.route = [EXIT, *path]
        self.next_cargo = w.now + 2.
        self.missed = 0
        yield from self.move(EXIT)
        yield from self.move(HOLD)
        if traffic.lane:
            self.change("outbound", f"在 H 点等待 {traffic.lane} 号通过 S 弯")
        while not traffic.outbound(self.name):
            yield
        self.change("outbound", f"获准通过 S 弯，前往 {int(self.bed[-1])} 号床")
        yield from self.move(path[-2], via=path[1:-2], yaw=0., precise=True)
        traffic.leave_lane(self.name)
        self.change("outbound", "已离开共用通道，正在床边对位")
        yield from self.move(path[-1], yaw=0., precise=True)
        stable = 0.
        deadline = w.now+5.
        while stable < .8:
            if w.now > deadline:
                raise MotionFailure("床边停靠超时")
            ok = (self.dog.speed <= .04 and self.dog.omega <= .1
                  and math.dist(self.dog.odom_pose[:2], path[-1]) < .04)
            stable = stable+w.dt if ok else 0.
            yield
        if not self.cargo("arrival")["ok"]:
            raise MotionFailure("床边到货复核失败")
        self.order["arrival_s"] = w.now
        self.change("unloading", "到床停稳，床边机械臂开始核验")
        arm = bedside.Unloader(w.model,w.data,self.bed,self.target,w.cameras.renderer,
                               output=self.folder)
        self.order["unload"] = arm.result
        for stage in arm.run():
            self.reason = "床边机械臂 · " + ARM_STAGE.get(stage, "核验与取放")
            yield
        if not arm.result["success"]:
            raise MotionFailure("床头柜放置未通过")
        self.order.update(delivered=True, delivered_s=w.now)
        self.change("returning", "药品已放上床头柜，等待返航通道")
        home = HOMES[self.name]
        self.route = [*reversed(path[:-1]), EXIT, TURN, home[:2]]
        while not traffic.return_trip(self.name,self.bed):
            yield
        self.change("returning","已取得返航通行权，自动返回装填区")
        yield from self.move(path[-2], yaw=0., reverse=True)
        yield from self.move(EXIT, via=path[-3::-1], yaw=math.pi)
        traffic.leave_lane(self.name)
        yield from self.move(TURN, yaw=-home[2], precise=True)
        yield from self.move(home[:2], yaw=home[2], precise=True)
        traffic.parked(self.name,self.bed)
        self.completed += 1
        self.order.update(returned=True, parked_s=w.now)
        self.target = self.bed = None
        self.trail = []
        self.change("idle", "已返回装填区，可以再次下单")


class World:
    """All mutable simulation state belongs to one thread, including both renderers."""
    def __init__(self, stack, seed=101, gait="pretrained", update=None):
        cv2.setNumThreads(1)
        self.seed, self.gait, self.update = seed, gait, update
        self.layout, self.paths = routes(seed)
        self.model, self.data = build(seed)
        self.dt = self.model.opt.timestep
        self.floor = self.model.geom("floor").id
        self.traffic = Traffic()
        self.events, self.orders = [], []
        self.loader = self.error = None
        self.available = list(bottles.COLORS)
        self.units = {name: Unit(self, name, go1_policy.load_network() if gait == "pretrained" else None)
                      for name in HOMES}
        for _ in range(200):
            for unit in self.units.values():
                unit.dog.step()
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.cameras = Cameras(self.model, self.data, stack)
        self._contacts()
        self.out = new_run_directory(f"fleet_{seed}", category="fleet")
        self.log = stack.enter_context((self.out/"trajectory.csv").open("w", encoding="utf-8", newline=""))
        self.writer = csv.writer(self.log)
        self.writer.writerow(["sim_s", "dog", "phase", "x", "y", "yaw", "speed", "lane",
                              "eval_true_x", "eval_true_y", "eval_true_yaw"])
        self.frames = {}
        self.ticks = 0
        self.min_dist = None
        self.min_gap = None
        self.concurrent = self.loaded_concurrent = 0.
        self.event("", "两只 Go1 已就位，等待下单")

    @property
    def now(self):
        return float(self.data.time)

    @property
    def busy(self):
        return any(u.task for u in self.units.values())

    def _contacts(self):
        m = self.model
        roots = m.body_rootid[m.geom_bodyid]
        groups = np.zeros(m.ngeom, np.uint8)
        for idx, u in enumerate(self.units.values(), 1):
            groups[roots == u.dog.body.id] = idx
        for root in ("base", *(bedside.prefix(b)+"base" for b in hospital.GOALS)):
            groups[roots == m.body(root).id] = 3
        for i in range(m.ngeom):
            if m.geom(i).name.startswith("ward_") or m.geom(i).name in ("worktop","ur_pedestal"):
                groups[i] = 4
        cross = np.zeros((5,5), bool)
        cross[1,2:] = cross[2:,1] = True
        cross[2,3:] = cross[3:,2] = True
        self.contact_table = cross[groups[:,None], groups[None,:]]

    def event(self, dog, message):
        print(f"{self.now:7.2f}  {dog}  {message}", flush=True)
        self.events.append(dict(t=round(self.now,3), dog=dog, message=message))
        self.save()

    def save(self):
        result = dict(seed=self.seed, gait=self.gait, layout=self.layout, paths=self.paths,
                      sim_s=self.now, events=self.events, orders=self.orders, error=self.error,
                      controller_pose="integrated local velocity and gyro from known starts",
                      min_trunk_distance_m=self.min_dist, min_predicted_gap_m=self.min_gap,
                      both_moving_s=self.concurrent,
                      both_loaded_moving_s=self.loaded_concurrent,
                      dogs={k:u.public() for k,u in self.units.items()})
        self.log.flush()
        tmp = self.out/"result.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                       default=lambda x: x.tolist(), allow_nan=False), encoding="utf-8")
        tmp.replace(self.out/"result.json")

    def order(self, dog, target, bed):
        if dog not in self.units or bed not in self.paths or target not in MEDICINE:
            raise ValueError("请指定机器狗、药品和床位")
        if self.error or self.units[dog].task:
            raise ValueError("机器狗尚未就绪")
        if target not in self.available:
            raise ValueError("该药品已被预约或送达，剩余订单完成后可重置场景")
        self.available.remove(target)
        self.units[dog].accept(target, bed)

    def snapshot(self, render=False):
        if render:
            for name, u in self.units.items():
                self.frames[name] = self.cameras.display(u)
        return dict(status="error" if self.error else "running", sim_s=round(self.now,3),
                    dogs={k:u.public() for k,u in self.units.items()}, lane=self.traffic.lane,
                    layout=self.layout, events=self.events[-80:], frames=self.frames.copy(),
                    available=self.available.copy(), error=self.error, run=self.out.name)

    def control(self, skip=None):
        for u in sorted(self.units.values(), key=lambda v: v.serial):
            if u.task and u is not skip:
                try:
                    next(u.task)
                except StopIteration:
                    u.task = None
                    self.save()
            u.dog.step()

    def after_step(self):
        self.ticks += 1
        contacts = self.data.contact
        a, b = contacts.geom.T
        bad = self.contact_table[a, b] & (contacts.efc_address >= 0)
        if bad.any():
            i = int(bad.argmax())
            names = [self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name
                     for g in (a[i],b[i])]
            raise MotionFailure("检测到意外接触 · "+" / ".join(names))
        if self.ticks % 10:
            return
        x,y = self.units.values()
        dist = math.dist(x.dog.odom_pose[:2], y.dog.odom_pose[:2])
        if not math.isfinite(dist) or dist < .87:
            raise MotionFailure("双狗间距不足，停止放行")
        if x.dog.speed > .06 and y.dog.speed > .06:
            self.concurrent += 10*self.dt
            if x.phase == y.phase == "outbound":
                self.loaded_concurrent += 10*self.dt
        if self.ticks % 50 == 0:
            gap = forecast_gap(x.motion(50*self.dt), y.motion(50*self.dt), horizon=.4)
            self.min_gap = gap if self.min_gap is None else min(self.min_gap, gap)
            if not math.isfinite(gap) or gap < .05:
                raise MotionFailure("预测到两狗外廓过近，仿真保护停机")
            dist = math.dist(x.dog.pose[:2], y.dog.pose[:2])
            self.min_dist = min(self.min_dist or dist, dist)
            for name, u in self.units.items():
                point = u.dog.odom_pose[:2]
                if u.trail and math.dist(point, u.trail[-1]) >= .065:
                    u.trail.append(point)
                self.writer.writerow([round(self.now,3), name, u.phase, *u.dog.odom_pose, u.dog.speed,
                                      self.traffic.lane, *u.dog.pose])
                if u.phase == "outbound" and self.now >= u.next_cargo:
                    check = u.cargo()
                    u.missed = 0 if check["ok"] else u.missed+1
                    u.next_cargo = self.now + (2. if not u.missed else .3)
                    if u.missed >= 2:
                        raise MotionFailure(f"{name} 号运输核验失败 · {check['reason']}")
        if self.update:
            self.update(self)

    def step(self):
        self.control()
        if self.loader:
            self.loader.load()
            self.loader = None
        mj.mj_step(self.model, self.data)
        self.after_step()

    def fail(self, reason):
        self.error = reason
        for u in self.units.values():
            if u.task:
                u.phase, u.reason = "error", "仿真已停止，请检查调度记录"
        self.event("", reason)
        for key, u in self.units.items():
            frame = self.cameras.display(u)
            (self.out/f"failure_{key}.jpg").write_bytes(base64.b64decode(frame.split(",")[1]))
