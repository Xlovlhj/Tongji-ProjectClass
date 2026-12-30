"""D2 fixed ten-trial protocol. Launch from the project root with python3 scripts/run_d2_trials.py."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone

from run_pick_place import ROOT, new_run_directory, use_project_environment

PROTOCOL_SEED = 20261225
NAMES = ['片剂瓶','糖浆瓶','滴眼液瓶']
CREATED = lambda: datetime.now(timezone.utc).isoformat(timespec='seconds')

def commit():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()

def store(path, data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def plan():
    from hospital import layout
    seeds=random.Random(PROTOCOL_SEED).sample(range(1000,10000),10)
    rows=[]
    for i,seed in enumerate(seeds):
        med=NAMES[i%3]
        bed=1+i%2
        scene=layout(seed)
        rects={key:scene[key] for key in ('cart','stand')}
        xy={key:[round((x0+x1)/2,4),round((y0+y1)/2,4)] for key,(x0,y0,x1,y1) in rects.items()}
        instr=f'把{med}送到{bed}号床'
        argv=['scripts/run_qwen.py','--instruction',instr,'--seed',str(seed),'--colors','white','white','white',
              '--distractors','2','--web','--speed','1']
        rows.append(dict(id=i+1,seed=seed,med=med,bed=bed,instruction=instr,argv=argv,
                         obstacle_center_xy_m=xy,obstacle_rectangles_m=rects))
    for key in ('cart','stand'):
        assert len(set(tuple(r['obstacle_center_xy_m'][key]) for r in rows))==10
    assert len(set((r['med'],r['bed']) for r in rows))==6
    return rows

def main():
    use_project_environment()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path,help='Resume an interrupted batch, never replay a completed trial.')
    parser.add_argument('--workers',type=int,choices=range(1,5),default=1,
                        help='同时运行的独立单狗仿真进程数，默认串行')
    parser.add_argument('--score-trace',action='store_true',help='记录每轮初始姿态与导航逐步评分数据')
    opt=parser.parse_args()
    import cv2,mujoco,numpy
    if opt.resume:
        folder=opt.resume.resolve()
        if folder.parent!=(ROOT/'output'/'dual_benchmark').resolve():raise ValueError('Wrong directory')
        saved=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
        assert commit()==saved['git'] and saved['trials']==json.loads(json.dumps(plan()))
    else:
        folder=new_run_directory('D2_ten',category='dual_benchmark')
        saved=dict(prepared_utc=CREATED(),git=commit(),selection_seed=PROTOCOL_SEED,
                   version={'python':sys.version.split()[0],'numpy':numpy.__version__,'mujoco':mujoco.__version__,
                            'opencv':cv2.__version__},
                   hashes={p.name:fingerprint(p) for p in sorted((ROOT/'scripts').glob('*.py'))},
                   trials=plan(), workers=opt.workers,
                   extra_args=['--score-trace'] if opt.score_trace else [])
        store(folder/'protocol.json',saved)
    print(folder.relative_to(ROOT),flush=True)
    print('PLAN',[(t['id'],t['seed'],t['med'],t['bed']) for t in saved['trials']],flush=True)
    def run_one(spec):
        idx=spec['id']
        record=folder/f'trial_{idx:02d}.json'
        if record.exists():return
        info=dict(id=idx,seed=spec['seed'],start_utc=CREATED(),interventions=0)
        if any(fingerprint(ROOT/'scripts'/f)!=h for f,h in saved['hashes'].items()):
            raise RuntimeError('Source changed; stop and inspect.')
        terminal=folder/f'trial_{idx:02d}.log'
        if terminal.exists():raise RuntimeError(f'Check prior incomplete trial before any new attempt: {terminal}')
        print('BEGIN',idx,spec['seed'],info['start_utc'],flush=True)
        tic=time.monotonic()
        with terminal.open('x',encoding='utf-8') as log:
            with subprocess.Popen([sys.executable,'-B','-u',*spec['argv'],*saved.get('extra_args',[])],cwd=ROOT,
                     stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     text=True,encoding='utf8',errors='replace') as proc:
                for line in proc.stdout:
                    if any(w in line.lower() for w in ('sk-ws-','bearer ','authorization:','api_key=')):continue
                    log.write(line);log.flush()
                    if line.startswith(str(ROOT/'output'/'dual_camera')+'/') and not info.get('path'):
                        path=Path(line.strip())
                        if path.parent==ROOT/'output'/'dual_camera' and path.name.endswith(f"_{spec['seed']}_BED_0{spec['bed']}"):
                            info['path']=path.relative_to(ROOT).as_posix()
                            print('OUTPUT',idx,info['path'],flush=True)
                info['exit']=proc.wait()
        info.update(end_utc=CREATED(),process_wall_s=round(time.monotonic()-tic,3))
        rr=ROOT/info.get('path','.')/'result.json'
        if rr.is_file():
            r=json.loads(rr.read_bytes())
            info.update(result_sha256=fingerprint(rr),sim_s=r.get('sim_s'),passed=r.get('passed'),reason=r.get('failure'),
                        status=r.get('qwen',{}).get('status'),command_ok=bool(r.get('command')),last_event=r.get('events',[{}])[-1].get('name'))
            (rr.parent/'terminal.log').write_bytes(terminal.read_bytes())
        else:
            info.update(passed=False,reason='MISSING_RESULT')
        store(record,info)
        print('END',idx,info['passed'],info.get('sim_s'),info.get('reason'),info.get('status'),flush=True)
        if info.get('reason')=='MISSING_RESULT' or any(x in str(info.get('status')) for x in ('QWEN_NETWORK','QWEN_HTTP_')):
            raise RuntimeError('Inspect service/initialization before resuming. Existing records retained.')
    pending = iter(t for t in saved['trials'] if not (folder/f"trial_{t['id']:02d}.json").exists())
    with ThreadPoolExecutor(max_workers=opt.workers) as pool:
        running = set()
        while True:
            for finished in list(running):
                if finished.done():
                    running.remove(finished)
                    finished.result()
            if len(running) < opt.workers:
                spec = next(pending, None)
                if spec:
                    running.add(pool.submit(run_one, spec))
                    if len(running) < opt.workers:
                        # Stagger fresh camera requests, including the first service check.
                        wait(running, timeout=18 if spec['id']==1 else 5, return_when=FIRST_COMPLETED)
                    continue
            if not running:
                break
            wait(running, return_when=FIRST_COMPLETED)
    print('BATCH COMPLETE',CREATED(),flush=True)

if __name__=='__main__':
    main()
