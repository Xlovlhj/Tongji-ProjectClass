"""Loopback-only simulation console. No shell commands, file browser or client credentials."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from urllib.parse import urlsplit, parse_qs
from pathlib import Path
import re
import subprocess
import sys
import threading

from run_pick_place import ROOT, use_project_environment
from run_qwen import DEFAULT_GAIT, add_gait_argument
from qwen_select import parse_order
from dual_web import metadata, image, render_page
from mission_clock import checked_rate

HERE=Path(__file__).resolve().parent
RUNS=ROOT/'output'/'dual_camera'
RUN=re.compile(r'\d{8}T\d{6}_\d{6}Z_\d+_BED_0[12]')
PICTURE=re.compile(r'frames/(?:\d{4,}[wbt]\.jpg|grid\d{4,}\.png)|qwen_input\.jpg|(?:pickup_rgb|selected|tray_loaded_view|basket_check|arrival)\.png')
lock=threading.Lock()
state=dict(busy=False,folder=None,lines=[],error=None,job=None,speed=1.,pipe=None,gait=DEFAULT_GAIT)


def send_rate(rate):
    # Caller holds lock. During launch mission() forwards the latest requested rate.
    if state['pipe'] is not None:
        state['pipe'].write(f'{rate:.2f}\n')
        state['pipe'].flush()
    state['speed']=rate


def mission(order,rate,gait):
    try:
        cmd=[sys.executable,'-B','-u',str(HERE/'run_qwen.py'),'--web','--instruction',order,
             '--gait',gait,'--speed',str(rate),'--speed-stdin','--seed','101','--colors','white','white','white','--distractors','2']
        with subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as p:
            with lock:
                state['pipe']=p.stdin
                if state['speed']!=rate:
                    send_rate(state['speed'])
            for line in p.stdout:
                line=line.rstrip()
                with lock:
                    if RUN.fullmatch(Path(line).name) and Path(line).parent==RUNS:
                        state['folder']=Path(line)
                        line='run / '+Path(line).name
                    if re.search(r'(?i)sk-|authorization|api[_ -]?key|bearer|token=',line):
                        line='[敏感输出已隐藏]'
                    state['lines'].append(line[:300])
            code=p.wait()
            if code:
                with lock:
                    state['error']='任务未通过，请查看终端。'
    except Exception as error:
        with lock:
            state['error']='启动失败 '+type(error).__name__
    finally:
        with lock:
            if state['folder']:
                try:
                    (state['folder']/'terminal.log').write_text('\n'.join(state['lines'])+'\n',encoding='utf8')
                except OSError:
                    state['error']='终端日志保存失败'
            state['pipe']=None
            state['busy']=False


def snapshot(since=None,inline=False):
    with lock:
        directory=state['folder']
        packet=dict(busy=state['busy'],lines=state['lines'][-120:],error=state['error'],record=None,
                    job=state['job'],rate=state['speed'],configured_gait=state['gait'])
    if not directory:
        return packet
    try:
        path=directory/'result.json'
        if not path.is_file():
            path=directory/'live.json'
        packet['revision']=f"{directory.name}.{path.stat().st_mtime_ns}.{int(packet['busy'])}"
        if packet['revision']==since:
            packet.update(unchanged=True,lines=packet['lines'] if packet['busy'] else [])
            return packet
        if path.name=='result.json':
            raw=json.loads(path.read_text(encoding='utf8'))
            # A missing policy can fail before the first camera frame or Qwen selection.
            if not raw.get('frames') and raw.get('failure'):
                packet['error']='任务初始化失败，请查看终端。'
                return packet
            data=metadata(directory,raw)
        else:
            data=json.loads((directory/'live.json').read_text(encoding='utf8'))
        # Static image names are relative to this run. The browser fetches the visible frames only.
        if (directory/'qwen_input.jpg').is_file():
            data['input']='qwen_input.jpg'
        if inline and data.get('live') and data.get('frames'):
            # One exposure per request avoids several SSH round trips for every update.
            frame=data['frames'][-1]
            for key in ('w','top','b'):
                if key in frame and PICTURE.fullmatch(frame[key]):
                    frame[key]=image(directory,frame[key])
            for n in data.get('navigation',[]):
                if n.get('map') and PICTURE.fullmatch(n['map']):
                    n['map']=image(directory,n['map'])
        packet['record']=data
    except (OSError,ValueError,KeyError):
        if not packet['busy']:
            packet['error']='本次运行未生成完整记录'
    return packet


class Console(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def local(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')

    def send(self,data,mime='application/json; charset=utf-8',code=200):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Cache-Control','private, max-age=3600' if mime.startswith('image/') else 'no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_GET(self):
        if not self.local():
            return self.send({},code=403)
        if self.path=='/':
            page=render_page()
            return self.send(page.encode(),'text/html; charset=utf-8')
        if self.path=='/state':
            return self.send(snapshot())
        if self.path.startswith('/pulse?'):
            since=parse_qs(urlsplit(self.path).query).get('since',[None])[0]
            return self.send(snapshot(since,inline=True))
        if self.path.startswith('/assets/'):
            run,_,name=self.path[8:].partition('/')
            if RUN.fullmatch(run) and PICTURE.fullmatch(name):
                path=(RUNS/run/name).resolve()
                if path.is_relative_to(RUNS.resolve()) and path.is_file():
                    return self.send(path.read_bytes(),'image/png' if name.endswith('png') else 'image/jpeg')
        return self.send({},code=404)

    def do_POST(self):
        if (not self.local() or self.path not in ('/start','/speed') or
                self.headers.get('Origin')!='http://'+self.headers.get('Host','') or
                self.headers.get('Content-Type')!='application/json'):
            return self.send({},code=403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=1024:
                raise ValueError()
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):
                raise ValueError()
            rate=checked_rate(body['rate'] if self.path=='/speed' else body.get('rate',1.))
        except (KeyError,TypeError,OverflowError,ValueError):
            return self.send({'error':'倍速范围为 0.10 到 4.00。'},code=400)
        if self.path=='/speed':
            with lock:
                if not state['busy'] or body.get('job')!=state['job']:
                    return self.send({'error':'本轮已结束，调速将应用于回放。'},code=409)
                try:
                    send_rate(rate)
                except (ValueError,OSError):
                    return self.send({'error':'本轮正在保存记录。'},code=409)
            return self.send({'rate':rate})
        try:
            order=body['instruction'].strip()
            parse_order(order)
        except (KeyError,TypeError,AttributeError,ValueError):
            return self.send({'error':'请输入一种药瓶和 1 或 2 号床，如「把糖浆瓶送到2号床」。'},code=400)
        with lock:
            if state['busy']:
                return self.send({'error':'当前任务尚未结束'},code=409)
            job=str(time.monotonic_ns())
            state.update(busy=True,folder=None,error=None,lines=['启动 MuJoCo · UR5e / Go1'],
                         speed=rate,job=job,pipe=None)
            gait=state['gait']
        threading.Thread(target=mission,args=(order,rate,gait),daemon=False).start()
        return self.send({'accepted':True,'job':job,'rate':rate},code=202)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    add_gait_argument(parser)
    args=parser.parse_args()
    use_project_environment()
    state['gait']=args.gait
    if RUNS.is_dir():
        for folder in sorted(RUNS.iterdir(),reverse=True):
            if RUN.fullmatch(folder.name) and (folder/'result.json').is_file() and (folder/'frames/0000t.jpg').is_file():
                state['folder']=folder
                terminal=folder/'terminal.log'
                if terminal.is_file():
                    state['lines']=terminal.read_text(encoding='utf8').splitlines()
                break
    with ThreadingHTTPServer(('127.0.0.1',args.port),Console) as server:
        print(f'http://127.0.0.1:{args.port}/',flush=True)
        server.serve_forever()
