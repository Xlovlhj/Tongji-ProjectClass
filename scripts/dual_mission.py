"""Two physical RGB-D streams, lidar, calibrated FK and contact feedback. No payload pose oracle."""
import csv
import json
import math
import random
import threading
import time
from contextlib import ExitStack
import cv2
import mujoco as mj
import numpy as np

from mission_clock import MissionClock, RateInput
import cargo_vision
import dispensary
import go1
import sorting_scene
import tray_vision as tv
import dual_vision as dv
from arm_control import Arm, MotionFailure, tool_orientation
from fixed_sensing import removal_matches
from handoff import HandoffGate
from handoff_station import arm_clearance
from hospital import GOALS, add_hospital, layout
from laser_slam import LaserSlam, add_sensors, SCAN_PERIOD
from navigation import NoPath
from run_handoff import write_json
from run_pick_place import new_run_directory,save_rgb
from slam_navigation import OccupancyGrid,OnlineRoute
from visual_loading import capture, wrist_calibration

BASKET='basket_camera'


def build(seed,count,with_ward=True):
    """Fixture generation is isolated from perception. Only two cameras survive compilation."""
    rng=random.Random(seed+301)
    offset=[rng.uniform(-.008,.008),rng.uniform(-.008,.008),rng.uniform(-.002,.002)]
    spec=dispensary.build_spec(offset,math.radians(rng.uniform(-5,5)))
    if with_ward:
        add_hospital(spec,layout(seed),.22)
    add_sensors(spec)
    sorting_scene.install(spec,count)
    for camera in list(spec.cameras):
        if camera.name not in (tv.WRIST,BASKET):
            spec.delete(camera)
    model=spec.compile()
    if sorted(model.camera(i).name for i in range(model.ncam)) != [BASKET,tv.WRIST]:
        raise RuntimeError("invalid two-camera inventory")
    return model


def require(ok,msg):
    if not ok:
        raise MotionFailure(msg)


def sensors(d):
    return np.linalg.norm(d.sensor("local_speed").data),np.linalg.norm(d.sensor("local_gyro").data)


def docked(m,d,feet,floor):
    v,w=sensors(d)
    if v>.025 or w>.08:
        return False
    support=set()
    for pair,address in zip(d.contact.geom,d.contact.efc_address):
        if address>=0 and floor in pair:
            support.update(feet.intersection(pair))
    return len(support)==4


def rgb_file(path,rgb):
    ok,buf=cv2.imencode(".jpg",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,82])
    require(ok,"JPEG_ERROR")
    path.write_bytes(buf.tobytes())


class Session:
    def __init__(self,args,out,r,stack):
        self.out,self.r,self.args=out,r,args
        self.gait_observer=None
        self.policy=None
        # Archived replay scripts predate --gait and use the analytic controller.
        mode=getattr(args,'gait','analytic')
        if mode not in ('pretrained','analytic'):
            raise ValueError('UNKNOWN_GO1_GAIT')
        r['gait_requested']=mode
        if mode=='pretrained' and not args.handoff_only:
            from go1_policy import load_network
            self.policy=load_network()
        m=self.m=build(args.seed,args.distractors,not args.handoff_only)
        self.s=args.qwen_selector
        self.s.dual=True
        self.s.prepare(m,r,out)
        self.s.info["method"]="dual_rgbd_v3"
        r.update(cameras=[m.camera(i).name for i in range(m.ncam)], stages=[], frames=[], tray_views={},
                 observations=[], events=[], checks=[], navigation=[], goals=GOALS, collision=False)
        self.d=dispensary.reset(m,args.seed,distractors=args.distractors)
        self.feet,self.floor=go1.foot_ids(m),m.geom('floor').id
        self.gate=HandoffGate(out.name,args.target,args.bed)
        self.gate.loading_timeout_s=48.
        self.arm=Arm(m,self.d,None,self.monitor)
        # Apply the same contact protection to every loose article, including props.
        for name in sorting_scene.EXTRAS[:args.distractors]:
            self.arm.payloads.update(m.geom(name+part).id for part in ('_body','_lid'))
        r['stages']=self.arm.stages
        self.hi=stack.enter_context(mj.Renderer(m,height=960,width=1280))
        self.cam=stack.enter_context(mj.Renderer(m,height=480,width=640))
        self.viewer=None
        self.display=mj.MjvCamera()
        mj.mjv_defaultCamera(self.display)
        self.display.type=mj.mjtCamera.mjCAMERA_FREE
        self.display.azimuth=90.
        self.display.elevation=-78.
        self.display.distance=2.0
        self.display.lookat[:]=[.20,.25,.32]
        self.web=args.web or args.video
        self.next_frame=self.next_live=0.
        if self.web:
            (out/'frames').mkdir()
        if args.view:
            from mujoco.viewer import launch_passive
            before=set(threading.enumerate())
            workers=[]
            stack.callback(lambda: [thread.join(timeout=5.) for thread in workers])
            self.viewer=stack.enter_context(launch_passive(m,self.d,show_left_ui=False,show_right_ui=False))
            workers.extend(set(threading.enumerate())-before)
            with self.viewer.lock():
                self.viewer.cam.type=mj.mjtCamera.mjCAMERA_FIXED
                self.viewer.cam.fixedcamid=m.camera(tv.WRIST).id
        self.phase=''
        self.clock=MissionClock(self.d.time,getattr(args,'speed',None),
                                RateInput(0) if getattr(args,'speed_stdin',False) else None)

    def event(self,name):
        if name!=self.phase:
            self.phase=name
            self.r['events'].append(dict(t=round(self.d.time,4),name=name))
            if self.web and self.r['frames']:
                self.publish()
            print(f'{self.d.time:6.2f}  {name}',flush=True)

    def publish(self):
        # In-memory snapshots for the local server. Never feed these images back.
        if not self.args.web:
            return
        from dual_web import metadata
        data=metadata(self.out,self.r)
        # The running console only needs the current exposure. Full history stays in result.json.
        data['frames']=data['frames'][-1:]
        data.update(sim_s=round(self.d.time,4),live=True,speed=self.clock.rate)
        if data['navigation']:
            latest=data['navigation'][-1]
            data['trail']=[[round(n['x'],3),round(n['y'],3)] for n in data['navigation'][::2]]
            last_map=next((n for n in reversed(data['navigation']) if n.get('map')),None)
            data['navigation']=[last_map,latest] if last_map and last_map is not latest else [latest]
        write_json(self.out/'live.json',json.loads(json.dumps(data,default=lambda a:a.tolist())))

    def record(self,nav=False,force=False):
        now=self.d.time
        if self.viewer and now>=self.next_live:
            require(self.viewer.is_running(),"VIEW_CLOSED")
            self.viewer.cam.fixedcamid=self.m.camera(BASKET if nav or self.phase in ('release','verify_cargo') else tv.WRIST).id
            self.viewer.set_texts((None,None,self.phase,self.args.bed))
            self.viewer.sync()
            self.next_live=now+.033
        if not self.web or (not force and now+1e-8<self.next_frame):
            return
        frames=self.r['frames']
        item=dict(t=round(now,4),phase=self.phase,joints=np.round(self.d.qpos[self.arm.qaddr],4).tolist())
        for camera,key in [(tv.WRIST,"w"),(BASKET,"b")]:
            if nav and key=="w":
                continue
            self.cam.update_scene(self.d,camera=camera)
            rgb=self.cam.render()
            if key=='b':
                rgb=cv2.resize(rgb,(400,300),interpolation=cv2.INTER_AREA)
            item[key]=f"frames/{len(frames):04d}{key}.jpg"
            rgb_file(self.out/item[key],rgb)
        # A viewer-only overview. Its tracking centre follows SLAM, never an actor.
        if nav and self.r['navigation']:
            n=self.r['navigation'][-1]
            self.display.lookat[:]=[n['x'],n['y'],.28]
            self.display.distance=4.8
            self.display.elevation=-83.
        self.cam.update_scene(self.d,camera=self.display)
        item['top']=f"frames/{len(frames):04d}t.jpg"
        rgb_file(self.out/item['top'],self.cam.render())
        frames.append(item)
        self.publish()
        # Record more often near 1x, decimate display frames only when the requested rate rises.
        factor=max(1.,self.clock.rate or 1.)
        self.next_frame=now+(.1*math.ceil(factor) if nav else .08*factor)

    def monitor(self,stage,m,d):
        self.clock.sync(d.time)
        self.event(stage)
        self.gate.update(d.time,dock_ok=docked(m,d,self.feet,self.floor),arm_status="running")
        require(self.gate.state=="LOADING",self.gate.failure_reason or "GATE_CLOSED")
        self.record()

    def settle(self,name):
        self.arm.begin(name)
        self.arm.hold(.18)
        self.arm.end()
        mj.mj_forward(self.m,self.d)

    def read_tray(self,name):
        rgb,depth=capture(self.cam,self.d,tv.WRIST)
        pose=wrist_calibration(self.m,self.d)
        view,marked=tv.localize(rgb,depth,tv.WRIST,pinch=(np.array(pose['pinch_position_m']),
                                                        np.array(pose['pinch_rotation'])))
        view.update(stamp_s=float(self.d.time),hand_eye=pose)
        self.r['tray_views'][name]=view
        save_rgb(self.out/(name+'.png'),marked)
        save_rgb(self.out/(name+'_rgb.png'),rgb)
        np.save(self.out/(name+'.npy'),depth,allow_pickle=False)
        return view

    def find_tray(self):
        # Search poses in the nominal loading bay, never a measured or simulated basket pose.
        a=self.arm
        axes=tool_orientation(math.pi)
        for i,eye in enumerate([[.54,.02,.75],[.51,.055,.78],[.57,-.02,.78]]):
            p=np.asarray(eye)-axes@tv.WRIST_OFFSET
            if a.solve(p,axes,self.d.qpos[a.qaddr].copy()) is None:
                continue
            a.move("scan_dock",p,axes,2.0)
            self.settle("dock_settle")
            view=self.read_tray(f"scan_{i}")
            if view['ok']:
                return view
        raise MotionFailure("NO_DOCK_MARKERS")

    def table(self,name):
        rgb,depth=capture(self.hi,self.d,tv.WRIST)
        pose=wrist_calibration(self.m,self.d)
        save_rgb(self.out/(name+'.png'),rgb)
        np.save(self.out/(name+'.npy'),depth,allow_pickle=False)
        write_json(self.out/(name+'.json'),pose)
        return rgb,depth,pose

    def cargo(self,save=None):
        rgb,depth=capture(self.cam,self.d,BASKET)
        obs,mark=cargo_vision.observe(rgb,depth,self.args.target,
                                     fovy=float(self.m.camera(BASKET).fovy[0]),selector=self.s)
        obs.update(round_id=self.out.name,stamp_s=float(self.d.time))
        if save:
            save_rgb(self.out/(save+'.png'),mark)
            save_rgb(self.out/(save+'_rgb.png'),rgb)
            np.save(self.out/(save+'.npy'),depth,allow_pickle=False)
        return obs

    def load(self):
        m,d,a,r=self.m,self.d,self.arm,self.r
        self.event("wait_dock")
        while self.gate.state=='WAIT_DOCK':
            self.clock.sync(d.time)
            self.gate.update(d.time,dock_ok=docked(m,d,self.feet,self.floor))
            if self.gate.state=='WAIT_DOCK':
                mj.mj_step(m,d)
        require(self.gate.state=='LOADING','DOCK_TIMEOUT')
        self.record(force=True)
        home=(d.site('grip_pinch').xpos.copy(),d.site('grip_pinch').xmat.reshape(3,3).copy(),d.qpos[a.qaddr].copy())
        a.forbidden |= a.payloads
        first=self.find_tray()
        r['initial_tray']=first
        a.move('return_home',home[0],home[1],1.75,home[2])
        # This is a wrist search waypoint, not a table plane or an XY segmentation boundary.
        axes=np.array([[-1.,0.,0.],[0.,.795,-.6067],[0.,-.6067,-.795]])
        axes[:,1:]/=np.linalg.norm(axes[:,1])
        a.move('scan_table',np.array([0.,.70,.65])-axes@tv.WRIST_OFFSET,axes,2.)
        self.settle('table_settle')
        self.event('qwen')
        rgb,dep,pose=self.table('pickup_rgb')
        self.record(force=True)
        self.clock.sync(d.time,force=True)
        with self.clock.hold("qwen_selection"):
            chosen=self.s.choose(rgb,dep,pose)
        require(chosen is not None,self.s.status)
        r['observations']=self.s.ordered
        r['surface']=pose['surface']
        save_rgb(self.out/'selected.png',dv.draw(rgb,self.s.ordered,chosen['slot']))
        self.record(force=True)
        self.settle("reobserve")
        _,dep2,pose2=self.table('recheck_rgb')
        again,plane=dv.measure(dep2,pose2)
        require(len(again)==len(self.s.ordered) and all(
            math.dist(i['center_xy_m'],j['center_xy_m'])<.005 and abs(i['height_m']-j['height_m'])<.004
            for i,j in zip(again,self.s.ordered)),'TABLE_CHANGED')
        chosen=again[chosen['slot']-1]
        plan=r['grasp']=dv.plan_grasp(chosen,again)
        print(f"深度测量 · {len(again)} 个候选，离桌 {plan['height_above_surface_m']*1000:.1f} mm，闭合角 {math.degrees(plan['close_yaw_world_rad']):.1f}°",flush=True)
        a.forbidden -= a.payloads
        grasp=np.array(plan['grasp_world_m'])
        pre,axes=a.pick(grasp,plan['close_yaw_world_rad'])
        r['grasp_ok']=a.pinch_verified and a.lift_verified
        floor=np.asarray(first['floor_world_m'])
        high=floor[2]+.27
        a.move('raise',np.r_[grasp[:2],high],axes,1.15)
        look=np.r_[floor[:2],high]-axes[:,0]*tv.WRIST_OFFSET[0]
        a.move('wrist_inspection',look,axes,1.85)
        self.settle('wrist_measurement')
        second=self.read_tray("tray_loaded_view")
        require(tv.agree(first,second),"TRAY_MOVED_OR_UNCERTAIN")
        seat=np.asarray(second['floor_world_m'])+np.asarray(second['rotation_world'])[:,2]*(plan['height_above_surface_m']+.010)
        r['release_xyz_m']=seat.tolist()
        a.place(seat,high,pre,axes,True)
        self.settle("verify_table")
        _,post,postpose=self.table('pickup_after')
        remaining,_=dv.measure(post,postpose)
        self.s.removal_ok=removal_matches(self.s.ordered,chosen['slot'],remaining)
        r['remaining']=remaining
        require(self.s.removal_ok,"WRONG_REMOVAL")
        a.move('exit_station',home[0],home[1],2.,home[2])
        self.settle('exit_clear')
        self.event('verify_cargo')
        next_frame=d.time
        while self.gate.state in ('LOADING','VERIFY'):
            self.clock.sync(d.time)
            obs=None
            if d.time+1e-8>=next_frame:
                obs=self.cargo('basket_check')
                r['checks'].append(obs)
                next_frame=d.time+.10
            cmd=self.gate.update(d.time,dock_ok=docked(m,d,self.feet,self.floor),
                arm_status="done",arm_clear=arm_clearance(m,d)['clear'],observation=obs)
            self.record()
            if cmd:
                require(cmd['target']==self.args.target and cmd['bed']==self.args.bed,'BAD_DISPATCH')
                r.update(loading_ok=True,command=cmd,handoff_s=d.time,gate=self.gate.receipt())
                write_json(self.out/'navigation_goal.json',cmd)
                self.event("released")
                return
            mj.mj_step(m,d)
        raise MotionFailure(self.gate.failure_reason or 'NO_DISPATCH')


    def navigate(self):
        from slam_navigation import ORIGIN, GRID_M
        m,d,r=self.m,self.d,self.r
        self.event('navigate')
        goal=GOALS[r['command']['bed']]
        dt=float(m.opt.timestep)
        period=round(.01/dt)
        scan_period=round(SCAN_PERIOD/dt)
        front=LaserSlam(m,self.args.seed,(*dispensary.DOCK,0.))
        mapper=OccupancyGrid()
        nav=OnlineRoute(goal,dt=dt*period)
        if self.policy is not None:
            from go1_policy import PretrainedGait
            gait=PretrainedGait(m,d,self.policy)
            r['gait']=gait.metadata
        else:
            gait=go1.Gait(m,d)
            r['gait']=dict(mode='analytic',inferences=0)
        self.gait=gait
        obstacles={i for i in range(m.ngeom) if m.geom(i).name.startswith('ward_')}
        command=(0.,0.)
        miss=bad=0
        stopped_since=None
        start=d.time
        r.update(plans=nav.plans,grid_origin=ORIGIN.tolist(),cell_m=GRID_M,travel_m=0.)
        last_xy=None
        with (self.out/'trajectory.csv').open('w',encoding='utf8',newline='') as f:
            log=csv.writer(f)
            log.writerow(['sim_s','slam_x','slam_y','slam_yaw','speed','omega','goal_distance','plan'])
            for tick in range(round(135/dt)):
                self.clock.sync(d.time)
                if tick%scan_period==0:
                    scan=front.scan(d)
                    miss=0 if not tick or front.matched else miss+1
                    require(miss<5,'LOCALIZATION_LOST')
                    if miss:
                        nav.hold=True
                    else:
                        mapper.update(front.origin,front.pose[2],*scan)
                        nav.update(mapper.grid,front.pose,d.time-start)
                    x,y,yaw=map(float,front.pose)
                    if last_xy is not None:
                        r['travel_m']+=math.dist(last_xy,(x,y))
                    last_xy=(x,y)
                    dist=math.dist(last_xy,goal)
                    v,w=map(float,sensors(d))
                    sample=dict(t=round(d.time,4),x=x,y=y,yaw=yaw,v=v,dist=dist,p=len(nav.plans),matched=not miss)
                    log.writerow([sample['t'],x,y,yaw,v,w,dist,len(nav.plans)])
                    if tick%(scan_period*4)==0:
                        sample['path']=nav.remaining(last_xy)
                        if self.web:
                            name=f'frames/grid{len(r["navigation"]):04d}.png'
                            palette=np.array([[44,35,25],[75,63,45],[207,222,212]],np.uint8)
                            require(cv2.imwrite(str(self.out/name),palette[np.flipud(mapper.grid).astype(int)+1]),'MAP_WRITE')
                            sample['map']=name
                    r['navigation'].append(sample)
                    if tick%round(1/dt)==0:
                        obs=self.cargo()
                        r['checks'].append(obs)
                        bad=0 if obs['ok'] else bad+1
                        if tick%round(2/dt)==0:
                            print(f"{d.time:6.2f}  SLAM · A* #{len(nav.plans)} · {dist:.2f} m · cargo {obs['reason']}",flush=True)
                        require(bad<2,'CARGO_LOST')
                    self.record(nav=True)
                    stopped=not miss and nav.follower.done and dist<=.22 and v<=.04 and w<=.10
                    if not stopped:
                        stopped_since=None
                    elif stopped_since is None:
                        stopped_since=d.time
                    stable=d.time-stopped_since if stopped_since is not None else 0.
                    if stable>=.8-1.e-8:
                        self.event('arrival')
                        obs=self.cargo('arrival')
                        r['checks'].append(obs)
                        self.record(nav=True,force=True)
                        require(obs['ok'],'ARRIVAL_CARGO_UNCONFIRMED')
                        r.update(arrival_ok=True,goal_error_est_m=dist,stopped_s=stable)
                        return
                if tick%period==0:
                    command=nav.command(front.pose)
                if self.policy is not None and nav.hold:
                    gait.apply(0., 0., protective_stop=True)
                else:
                    gait.apply(*command)
                mj.mj_step(m,d)
                mj.mj_forward(m,d)
                if self.gait_observer is not None:
                    self.gait_observer(self)
                front.predict(d,dt)
                if any(addr>=0 and (a in obstacles or b in obstacles)
                       for (a,b),addr in zip(d.contact.geom,d.contact.efc_address)):
                    r['collision']=True
                    raise MotionFailure('WARD_COLLISION')
        raise MotionFailure('NAVIGATION_TIMEOUT')


def score_trace(session, stack):
    """Independent scoring file. No values are returned to the controller."""
    d = session.d
    bottle = d.body("box_" + session.args.target)
    tray = d.body("basket")
    trunk = d.body("go1_trunk")
    write_json(session.out / "initial_eval.json", dict(
        evaluation_only=True, sim_s=float(d.time), target=session.args.target,
        target_world_xyz_m=bottle.xpos.tolist(), target_world_quat_wxyz=bottle.xquat.tolist(),
        target_world_yaw_rad=math.atan2(bottle.xmat[3], bottle.xmat[0])))
    stream = stack.enter_context((session.out / "motion_eval.csv").open("w", encoding="utf8", newline=""))
    writer = csv.writer(stream)
    writer.writerow(["sim_s", "forward_cmd", "yaw_cmd", "vx", "wz", "true_x", "true_y",
                     "bottle_tray_x", "bottle_tray_y", "bottle_tray_z", "bottle_tilt_rad"])
    vx = d.sensor("local_speed").data
    gyro = d.sensor("local_gyro").data

    def observe(s):
        rel = tray.xmat.reshape(3, 3).T @ (bottle.xpos - tray.xpos)
        up = tray.xmat[2::3] @ bottle.xmat[2::3]
        writer.writerow([round(d.time, 6), getattr(s.gait, "forward_cmd", None),
                         getattr(s.gait, "yaw_cmd", None), vx[0], gyro[2], *trunk.xpos[:2],
                         *rel, math.acos(max(-1., min(1., up)))])
    return observe


def run(args, *, out=None):
    cv2.setNumThreads(1)
    if out is None:
        out=new_run_directory(f'{args.seed}_{args.bed}',category='dual_camera')
    print(out,flush=True)
    start=time.monotonic()
    r=dict(run_id=out.name,seed=args.seed,bed=args.bed,handoff_only=args.handoff_only,
           passed=False,loading_ok=False,arrival_ok=False,failure=None)
    session=None
    try:
        with ExitStack() as stack:
            session=Session(args,out,r,stack)
            if getattr(args, "score_trace", False):
                session.gait_observer = score_trace(session, stack)
            session.load()
            if not args.handoff_only:
                session.navigate()
            session.clock.sync(session.d.time,force=True)
            r['passed']=True
    except (MotionFailure,NoPath,ValueError) as exc:
        r['failure']=str(exc)
    except Exception as exc:
        r['failure']=type(exc).__name__
        raise
    finally:
        if session:
            r["timing"]=session.clock.stats(session.d.time)
        r.update(wall_s=round(time.monotonic()-start,3),sim_s=round(session.d.time,4) if session else 0.)
        write_json(out/'result.json',json.loads(json.dumps(r,default=lambda a:a.tolist())))
        print('PASS' if r['passed'] else r['failure'],r['sim_s'],'s',flush=True)
        # A simulation error can leave useful observations before a failed step.
        if r.get('frames'):
            from dual_web import export
            export(out,args.web,args.video)
    return r
