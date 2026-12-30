"""Offline audit of a fixed dual-camera experiment. No simulator, inference, or robot commands."""
import argparse
import csv
from pathlib import Path
import json
import math
import hashlib
from collections import Counter
from statistics import mean, stdev, median
import numpy as np

CN={'tablets':'片剂瓶','syrup':'糖浆瓶','drops':'滴眼液瓶','other':'干扰物','unknown':'未识别'}
ARTICLES=['tablets','syrup','drops','jar','carton']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def csvout(path,head,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
def expected(seed):
    # Reconstruct the generator's left-to-right identities only, without reading any actor position.
    lanes=np.random.default_rng(seed+9331).permutation(5)
    ordered=[n for i,n in sorted(zip(lanes,ARTICLES),reverse=True)]
    return ordered,['other' if k in ('jar','carton') else k for k in ordered]
def rows_for(root):
    cfg=read(root/'protocol.json')
    paths=root/'检查点' if (root/'检查点').is_dir() else root
    assert len(cfg['trials'])==len(set(s['seed'] for s in cfg['trials']))==10
    for k in ['cart','stand']:
        assert len({tuple(s['obstacle_center_xy_m'][k]) for s in cfg['trials']})==10
    for p in cfg['trials']:
        statfile=paths/f"trial_{p['id']:02}.json"
        if not statfile.exists():continue
        stat=read(statfile)
        folder=(root/'原始记录'/Path(stat['path']).name if (root/'原始记录').is_dir()
                else root.parents[2]/stat['path'])
        assert sha(folder/'result.json')==stat['result_sha256']
        yield p,stat,folder,read(folder/'result.json')

def audit(root,complete=True):
    data=list(rows_for(root))
    if complete:assert len(data)==10
    out=root/'汇总分析'
    out.mkdir(exist_ok=True)
    rows=[];classes=[];motion=[];joints=[];nav=[];checks=[];hashes=[];obs=[]
    labels={'scan_dock':'扫描背筐','return_home':'回位','scan_table':'观察药台','pregrasp':'预抓取','approach':'下探','test_lift':'试提','raise':'抬升',
            'wrist_inspection':'复测筐位','carry':'搬运','lower':'下放','retreat':'回撤','clear_basket':'避开背筐','park_arm':'回看药台','exit_station':'退出工位'}
    for p,record,folder,r in data:
        i=p['id'];seed=p['seed'];bed=p['bed'];q=r['qwen'];choice=q.get('decision',{})
        assert record['seed']==seed==r['seed'] and r['run_id']==folder.name
        assert r['bed']==f'BED_0{bed}' and p['instruction']==q['instruction'] and not r['handoff_only']
        assert sorted(r['cameras'])==['basket_camera','wrist_camera']
        assert q['model']=='qwen3-vl-plus' and q['distractors']==2 and set(q['colors'].values())=={'white'}
        assert q['method']=='dual_rgbd_v3' and CN[q['medicine']]==p['med']
        shape,expected_items=expected(seed)
        target=expected_items.index(q['medicine'])+1
        chosen=choice.get('slot')
        numright=sum(a==b for a,b in zip(expected_items,choice.get('items',[])))
        ischoice=q['status']=='ACCEPTED' and chosen==target and choice.get('bed')==bed
        photo=folder/'qwen_input.jpg'
        photo_hash=sha(photo) if photo.exists() else ''
        if choice:
            classes.extend([[i,seed,n+1,shape[n],expected_items[n],v,int(v==expected_items[n]),int(n+1==target),int(n+1==chosen)] for n,v in enumerate(choice['items'])])
        else:classes.append([i,seed,None,None,None,None,None,None,None])
        grip=r.get('grasp',{})
        stage={s['name']:s for s in r['stages']}
        ts=r['timing'];delivery=r.get('command');launched=bool(delivery)
        t0=ts['start_sim_s'];t1=r.get('handoff_s')
        if launched:assert delivery['bed']==r['bed'] and len(r['gate']['commands'])==1
        arrived=bool(r.get('arrival_ok'))
        successful=bool(ischoice and r['passed'] and r['loading_ok'] and r['grasp_ok'] and arrived and not r['collision'])
        count=len(r['checks']);ok=sum(1 for v in r['checks'] if v['ok'])
        elapsed=r['sim_s']-t0
        if arrived:
            x=r['navigation'][-1]
            assert not r['collision'] and r['checks'][-1]['ok'] and x['dist']<=.22 and r['stopped_s']>=.79999
            assert abs(x['dist']-math.dist([x['x'],x['y']],r['goals'][r['bed']]))<1e-7
            assert abs(x['dist']-r['goal_error_est_m'])<1e-8
        assert abs(ts['elapsed_sim_s']-elapsed)<1e-5
        err=[s['error_m']*1e3 for s in r['stages'] if 'error_m' in s]
        floor=r.get('tray_views',{}).get('tray_loaded_view',{}).get('floor_world_m')
        drift=(1000*math.dist(floor,r['initial_tray']['floor_world_m']) if floor else None)
        line=dict(id=i,seed=seed,med=p['med'],bed=bed,cart_x=p['obstacle_center_xy_m']['cart'][0],cart_y=p['obstacle_center_xy_m']['cart'][1],
            stand_x=p['obstacle_center_xy_m']['stand'][0],stand_y=p['obstacle_center_xy_m']['stand'][1],
            ref=target,slot=chosen,nlabels=numright if choice else None,chosen_ok=int(ischoice),
            grasp_ok=int(bool(r.get('grasp_ok'))),loaded=int(bool(r.get('loading_ok'))),started=int(launched),
            arrived=int(arrived) if launched else None,passed=int(successful),program=int(bool(r['passed'])),
            start=t0,end=r['sim_s'],handoff=t1,arm=(t1-t0 if launched else None),
            nav=(r['sim_s']-t1 if launched else None),total=elapsed,
            request=q.get('elapsed_s'),hold=sum(v['wall_s'] for v in ts['holds']),wall=ts['elapsed_wall_s'],
            rate=ts['effective_rate'],distance=r.get('travel_m'),plans=len(r.get('plans',[])) if launched else None,
            replans=max(0,len(r.get('plans',[]))-1) if launched else None,
            residual=100*r['goal_error_est_m'] if arrived else None,stationary=r.get('stopped_s'),
            checks=count,ok=ok,contact=int(r['collision']),interventions=record['interventions'],
            grip_mm=grip.get('height_above_surface_m',0)*1e3 if grip else None,
            angle=math.degrees(grip['close_yaw_world_rad']) if grip else None,
            margin=grip.get('clearance_m',0)*1e3 if grip else None,drift=drift,gate=r.get('gate',{}).get('confirmed_frames'),
            arm_err=mean(err) if err else None,arm_max=max(err,default=None),last=r['events'][-1]['name'],reason=(r.get('failure') or ('TARGET_MISMATCH' if not ischoice else '')),
            run_id=r['run_id'],order=p['instruction'])
        rows.append(line)
        print(i,seed,p['med'],bed,target,chosen,line['nlabels'],line['passed'],round(elapsed,3),line['reason'])
        hashes.append([i,r['run_id'],sha(folder/'result.json'),photo_hash])
        for j,item in enumerate(r.get('observations',[]),1):
            obs.append([i,seed,j,shape[j-1] if len(r['observations'])==5 else '',*item['center_xy_m'],item['height_m'],item['radius_m'],item['table_z_m'],*item['center_px']])
        for idx,s in enumerate((z for z in r['stages'] if 'target_pinch_world_m' in z),1):
            motion.append([i,seed,idx,s['name'],labels.get(s['name'],s['name']),s['start_s'],s.get('end_s'),*s['target_pinch_world_m'],s['error_m']*1000 if 'error_m'in s else None,s.get('angle_error_rad'),int(s['success'])])
        for f in r['frames']:
            if f['t']<=(t1 if launched else r['sim_s'])+1.e-6:
                joints.append([i,seed,f['t'],f['phase'],*f['joints']])
        for a in r['navigation']:
            nav.append([i,seed,bed,a['t'],a['x'],a['y'],a['yaw'],a['v'],a['dist'],a['p'],int(a['matched'])])
        for c in r['checks']:
            xy=c.get('center_basket_xy_m') or (None,None)
            checks.append([i,seed,c['stamp_s'],*xy,int(c['ok']),c.get('reason')])
    rawheaders='序号 种子 药瓶 床号 护理车X_m 护理车Y_m 支架X_m 支架Y_m 目标编号 千问编号 正确标签数 选对 试提通过 装药通过 已放行 导航送达 完整成功 程序通过 初始时刻_s 结束时刻_s 放行时刻_s 装药耗时_s 导航耗时_s 本轮仿真耗时_s 千问请求_s 选药暂停_s 现实耗时_s 运动实际倍速 估计路程_m 总规划次数 重规划次数 估计距目标_cm 停稳_s 复核总帧 复核通过帧 病房碰撞 人工干预次数 夹持离桌_mm 闭合角_deg 邻物间隙_mm 背筐双观察差_mm 放行确认帧数 段末平均误差_mm 段末最大误差_mm 最后事件 失败原因 运行编号 任务指令'.split()
    assert len(rows[0])==len(rawheaders),(len(rows[0]),len(rawheaders))
    csvout(out/'01_逐轮结果.csv',rawheaders,[[round(v,6) if isinstance(v,float) else v for v in r.values()] for r in rows])
    csvout(out/'02_候选物分类核对.csv','序号 种子 候选编号 布置物体 标准类别 千问类别 预测正确 指令目标 被选中'.split(),classes)
    csvout(out/'03_夹爪目标与段末误差.csv','序号 种子 段编号 英文动作 动作 起点_s 终点_s 目标X_m 目标Y_m 目标Z_m 位置误差_mm 姿态误差_rad 通过'.split(),motion)
    csvout(out/'04_机械臂关节角.csv','序号 种子 仿真时刻_s 阶段 shoulder_pan_rad shoulder_lift_rad elbow_rad wrist_1_rad wrist_2_rad wrist_3_rad'.split(),joints)
    csvout(out/'05_SLAM定位与规划.csv','序号 种子 床号 仿真时刻_s 估计X_m 估计Y_m 估计航向_rad 速度_m_s 估计距目标_m 规划序号 匹配有效'.split(),nav)
    csvout(out/'06_背筐采样.csv','序号 种子 时刻_s 筐内X_m 筐内Y_m 复核通过 原因'.split(),checks)
    csvout(out/'07_传感器观测.csv','序号 种子 编号 道具 观测X_m 观测Y_m 高度_m 半径_m 桌高_m 质心u_px 质心v_px'.split(),obs)
    csvout(out/'08_证据校验.csv',['序号','运行编号','result.json SHA256','qwen_input.jpg SHA256'],hashes)
    passed=[v for v in rows if v['passed']]
    def stats(lst,field):
        z=[k[field] for k in lst if k[field] is not None]
        return dict(n=len(z),mean=mean(z),sd=stdev(z) if len(z)>1 else None,min=min(z),max=max(z),median=median(z)) if z else None
    metrics=['arm','nav','total','request','distance','replans','residual','wall','rate','arm_err','arm_max','drift']
    statsall={name:{m:stats(sub,m) for m in metrics} for name,sub in [('complete',passed),('bed1',[x for x in passed if x['bed']==1]),('bed2',[x for x in passed if x['bed']==2]),('attempts',rows)]}
    statsall['tally']={k:sum(x[k] or 0 for x in rows) for k in ['chosen_ok','grasp_ok','loaded','started','arrived','passed','program','contact','interventions','checks','ok','nlabels']}
    statsall['tally'].update(unique_inputs=len({h[-1] for h in hashes if h[-1]}),all5=sum(x['nlabels']==5 for x in rows),replies=sum(x['nlabels'] is not None for x in rows))
    (out/'metrics.json').write_text(json.dumps({'trials':rows,'stats':statsall},indent=2,ensure_ascii=False),encoding='utf8')
    print(statsall['tally'])
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--interim',action='store_true')
    args=p.parse_args()
    audit(args.folder.resolve(),not args.interim)
