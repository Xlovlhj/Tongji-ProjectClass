"""Audit the fixed ten-seed Go1 policy trials and compare a separate analytic baseline.
Only reads recorded files. No API or simulator calls.
"""
import math,json,csv,sys,hashlib,argparse,statistics as st
from pathlib import Path
from collections import Counter
from analyze_d2_trials import audit, csvout, rows_for, read, sha
VERSION='197873c3acbf1b2dfd69ad41a94d3f7041532a30'
WEIGHT='386cde6a1eac679e2f2a313ade2b395d9f26905b151ee3b019c2c4163d49b6f2'
MODEL='d59156e099a8785dd58fbce2e25a6ee1f7b5800c'
def stats(a):
 a=[x for x in a if x is not None]
 return dict(n=len(a),mean=st.mean(a),sd=st.stdev(a) if len(a)>1 else None,min=min(a),max=max(a),median=st.median(a)) if a else dict(n=0)
def rd_csv(f):
 with f.open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def check(root,base,complete=True):
 assert read(root/'protocol.json')['trials']==read(base/'protocol.json')['trials']
 before=read(base/'汇总分析/metrics.json')['trials']
 prev_hashes=rd_csv(base/'汇总分析/08_证据校验.csv')
 rows=audit(root,complete)
 out=root/'汇总分析'
 timeline=[];compare=[];items=[];failed=[];navigation=[]
 for z,(p,record,folder,r) in zip(rows,rows_for(root)):
    i=p['id'];old=before[i-1]
    assert (i,z['seed'],z['order'],z['bed'])==(old['id'],old['seed'],old['order'],old['bed'])
    assert r['gait_requested']=='pretrained' and record['interventions']==0
    assert record['last_event']==r['events'][-1]['name'] and record['passed']==r['passed']
    good=bool(z['passed']);sent=bool(z['started'])
    assert good==bool(z['program'])
    gait=r.get('gait',{})
    n=gait.get('inferences',0)
    assert sent==bool(r['navigation'])
    if sent:
        assert gait['mode']=='pretrained' and gait['sha256']==WEIGHT and gait['commit']==MODEL
        assert gait['engine']=='OpenCV DNN' and gait['policy_dt_s']==.02 and n>0
        assert len(gait['motors'])==12 and gait['action_scale']==.5
        assert abs(n*.02-z['nav'])<.02001,(z['id'],n,z['nav'])
        points=rd_csv(folder/'trajectory.csv')
        assert len(points)==len(r['navigation'])
        end=r['navigation'][-1];last_t=end['t']
        assert abs(math.dist([end['x'],end['y']],r['goals'][r['bed']])-end['dist'])<1e-7
        speed=float(points[-1]['speed']);yaw=float(points[-1]['omega'])
        assert abs(end['v']-speed)<1e-6
        if good:
            assert r['stopped_s']>=.79999 and end['matched'] and speed<=.04 and yaw<=.10
            assert r['checks'][-1]['ok'] and z['residual']<=22 and not r['collision']
        else:assert z['residual'] is None
        navigation.append(z)
    else:
        assert not r['navigation'] and not n
        end={};last_t=None;speed=yaw=None
    found=[w for w in r['checks'] if not w['ok']]
    if z['reason']=='CARGO_LOST':assert all(not w['ok'] for w in r['checks'][-2:]) and len(found)>=2
    dlast=end.get('dist')
    dt=round(z['nav']-old['nav'],5) if good and old['passed'] else None
    same=sha(folder/'qwen_input.jpg')==prev_hashes[i-1]['qwen_input.jpg SHA256']
    comparison=dict(id=i,seed=z['seed'],med=z['med'],bed=z['bed'],same=int(same),
          prev_slot=old['slot'],slot=z['slot'],prev_result=old['reason'] or '送达',result=z['reason'] or '送达',
          prev_completed=old['passed'],completed=z['passed'],prev_nav=old['nav'],nav=z['nav'],diff=dt,
          prev_residual=old['residual'],residual=z['residual'],prev_run=old['run_id'],run=z['run_id'])
    compare.append(comparison)
    items.append(dict(id=i,seed=p['seed'],requested=r['gait_requested'],mode=gait.get('mode'),inferences=n,dt=gait.get('policy_dt_s'),
        nav=z['nav'],last_scan_s=last_t,last_goal_m=dlast,last_v=speed,last_omega=yaw,path_m=z['distance'],replans=z['replans'],ok=z['ok'],
        bad=len(found),checks=z['checks'],first_bad=round(found[0]['stamp_s'],4) if found else None,collision=z['contact'],status=z['reason'] or '送达',
        model=gait.get('commit'),weight=gait.get('sha256'),run=z['run_id']))
    frame_paths={r['frames'][-1]['b']} if r.get('frames') else set()
    if sent:
        targets=[last_t-offset for offset in (0,1,2,4,8)]+[t['stamp_s'] for t in found]
        frame_paths.update(min(r['frames'],key=lambda f:abs(f['t']-t))['b'] for t in targets)
    assert all((folder/k).is_file() for k in frame_paths)
    for k,w in enumerate(r['checks']):
        cand=w.get('candidates',[]);cand=cand[0] if len(cand)==1 else {}
        xy=cand.get('center_xy_m');height=cand.get('height_m')
        frame=min(r['frames'],key=lambda f:abs(f['t']-w['stamp_s'])) if r.get('frames') else None
        timeline.append([i,p['seed'],k+1,round(w['stamp_s'],4),int(w['ok']),w.get('reason'),len(w.get('candidates',[])),w.get('depth_measured_fraction'),
           xy[0]*1000 if xy else None,xy[1]*1000 if xy else None,math.hypot(*xy)*1000 if xy else None,height*1000 if height else None,
           frame['t'] if frame and frame['b'] in frame_paths else None,frame['b'] if frame and frame['b'] in frame_paths else None])
    if not good:failed.append(dict(id=i,seed=p['seed'],reason=z['reason'],last=z['last'],bad=[dict(t=round(w['stamp_s'],4),why=w['reason']) for w in found]))
 csvout(out/'09_预训练步态执行.csv','序号 种子 请求步态 实际步态 策略动作更新次数 更新周期_s 导航执行_s 末次激光时刻_s 末次估计距目标_m 末次线速度_mps 末次角速度_radps 估计路程_m 重规划次数 背筐通过 不通过 总核验 首次未通过时刻_s 病房碰撞 结果 上游版本 权重SHA256 运行编号'.split(),[list(it.values()) for it in items])
 csvout(out/'10_两版同种子对照.csv','序号 种子 药瓶 床号 编号图一致 解析编号 预训练编号 解析结果 预训练结果 解析完成 预训练完成 解析导航_s 预训练导航_s 均送达时导航差_新减旧_s 解析停靠_cm 预训练停靠_cm 解析运行编号 预训练运行编号'.split(),[list(it.values()) for it in compare])
 csvout(out/'11_背筐候选与核验.csv','序号 种子 核验序号 仿真时刻_s 复核通过 状态 候选数 深度覆盖率 候选X_mm 候选Y_mm 候选平面距离_mm 候选高度_mm 本包最近帧时刻_s 本包最近帧文件'.split(),timeline)
 pairs=[x for x in compare if x['diff'] is not None]
 measures={'tested_revision':VERSION,'launch_head':read(root/'protocol.json')['git'],'policy_revision':MODEL,'failed':failed,
    'totals':{'n':len(rows),'same_images':sum(x['same'] for x in compare),'attempted_nav':len(navigation),
    'inferences':sum(x['inferences'] for x in items),'replans':sum(z['replans'] for z in navigation),
    'checks':len(timeline),'ok':sum(t[4] for t in timeline),'reasons':dict(Counter(z['reason'] or 'DELIVERED' for z in rows))},
    'paired':{'ids':[x['id'] for x in pairs],**{key:stats([x[key] for x in pairs]) for key in ['prev_nav','nav','diff','prev_residual','residual']}},
    'gait':items,'comparison':compare}
 (out/'policy_audit.json').write_text(json.dumps(measures,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
 print('New batch',measures['totals'])
 print('Successful pairs only',measures['paired']['ids'],measures['paired']['diff'])
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('new',type=Path);p.add_argument('baseline',type=Path)
 p.add_argument('--interim',action='store_true')
 a=p.parse_args()
 check(a.new.resolve(),a.baseline.resolve(),not a.interim)
