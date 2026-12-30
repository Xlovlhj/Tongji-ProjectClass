"""Loopback-only simulation console. No shell commands, file browser or client credentials."""
import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import urlsplit, parse_qs
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

from run_pick_place import ROOT, new_run_directory, use_project_environment
from run_qwen import DEFAULT_GAIT, add_gait_argument
from qwen_select import parse_order
from dual_web import metadata, image, render_page
from mission_clock import checked_rate
from fleet_web import FleetService

HERE=Path(__file__).resolve().parent
fleet = FleetService()
FLEET_PROOF = re.compile(
    r'\d{8}T\d{6}_\d{6}Z_fleet_\d+/\d{2}_[AB]_(?:red|green|blue)_BED_0[12]/'
    r'(?:pickup|basket|bedside_tray|bedside_cabinet)\.png')
RUNS=ROOT/'output'/'dual_camera'
RUN=re.compile(r'\d{8}T\d{6}_\d{6}Z_\d+_BED_0[12]')
PICTURE=re.compile(r'frames/(?:\d{4,}[wbt]\.jpg|grid\d{4,}\.png)|qwen_input\.jpg|(?:pickup_rgb|selected|tray_loaded_view|basket_check|arrival)\.png')
lock=threading.Lock()
state=dict(busy=False,folder=None,lines=[],error=None,job=None,speed=1.,pipe=None,gait=DEFAULT_GAIT,
           order=None,exit_code=None)
SENSITIVE=re.compile(r'sk-|authorization|api[_ -]?key|bearer|token\s*[:=]',re.I)


def send_rate(rate):
    # Caller holds lock. During launch mission() forwards the latest requested rate.
    if state['pipe'] is not None:
        state['pipe'].write(f'{rate:.2f}\n')
        state['pipe'].flush()
    state['speed']=rate


def mission(order,rate,gait,folder):
    code=None
    errors=[]
    try:
        cmd=[sys.executable,'-B','-u',str(HERE/'run_qwen.py'),'--web','--video',
             '--console-run-id',folder.name,'--instruction',order,
             '--gait',gait,'--speed',str(rate),'--speed-stdin','--seed','101','--colors','white','white','white','--distractors','2']
        with ExitStack() as stack:
            log=stack.enter_context((folder/'terminal.log').open('x',encoding='utf8'))
            p=stack.enter_context(subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace'))
            with lock:
                state['pipe']=p.stdin
                if state['speed']!=rate:
                    send_rate(state['speed'])
            for line in p.stdout:
                # Keep whitespace, empty lines and an unterminated final line.
                # Filter before exposing the same text in the browser and on disk.
                if SENSITIVE.search(line):
                    line='[敏感输出已隐藏]'+('\n' if line.endswith('\n') else '')
                with lock:
                    state['lines'].append(line)
                if log is not None:
                    try:
                        log.write(line)
                        log.flush()
                    except OSError:
                        log=None
                        errors.append('终端日志写入失败，请从网页下载。')
            code=p.wait()
        if code:
            errors.append(f'任务进程退出码 {code}，请查看终端。')
    except Exception as error:
        errors.append('任务进程或日志异常 · '+type(error).__name__)
    finally:
        with lock:
            state.update(pipe=None,busy=False,exit_code=code,error=' '.join(errors) or None)


def snapshot(since=None,inline=False,*,job=None,offset=0,terminal_only=False):
    with lock:
        directory=state['folder']
        # A cursor belongs to one launch only. A new tab or job starts at line zero.
        if job!=state['job'] or not 0<=offset<=len(state['lines']):
            offset=0
        packet=dict(busy=state['busy'],lines=state['lines'][offset:],offset=offset,
                    error=state['error'],record=None,exit_code=state['exit_code'],order=state['order'],
                    job=state['job'],rate=state['speed'],configured_gait=state['gait'])
    if terminal_only or not directory:
        return packet
    try:
        path=directory/'result.json'
        if packet['busy'] and not path.is_file():
            path=directory/'live.json'
        packet['saving']=packet['busy'] and path.name=='result.json'
        packet['video']=not packet['busy'] and (directory/'dual.mp4').is_file()
        packet['replay']=not packet['busy'] and (directory/'demo.html').is_file()
        packet['revision']=f"{directory.name}.{path.name}.{path.stat().st_mtime_ns}.{int(packet['busy'])}"
        if packet['revision']==since:
            packet['unchanged']=True
            return packet
        raw=json.loads(path.read_text(encoding='utf8'))
        if raw.get('run_id')!=directory.name:
            raise ValueError('run_id mismatch')
        if path.name=='result.json':
            # A missing policy can fail before the first camera frame or Qwen selection.
            if not raw.get('frames') and raw.get('failure'):
                packet['error']='任务初始化失败，请查看终端。'
                return packet
            data=metadata(directory,raw)
        else:
            data=raw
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
            packet['error']=packet['error'] or '本次运行未生成完整记录，请查看终端。'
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

    def recording(self,run,*,video):
        with lock:
            ready=run==state['job'] and not state['busy']
        if not ready or not RUN.fullmatch(run):
            return self.send({},code=404)
        path=RUNS/run/('dual.mp4' if video else 'demo.html')
        if path.resolve()!=path or not path.is_file():
            return self.send({},code=404)
        with path.open('rb') as stream:
            self.send_response(200)
            if video:
                self.send_header('Content-Type','video/mp4')
                self.send_header('Content-Disposition',f'attachment; filename="{run}.mp4"')
            else:
                # The self-contained recording needs neither local APIs nor network access.
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Content-Security-Policy',
                    "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:")
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(path.stat().st_size))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            try:
                shutil.copyfileobj(stream,self.wfile)
            except (BrokenPipeError,ConnectionResetError):
                pass

    def do_GET(self):
        if not self.local():
            return self.send({},code=403)
        if self.path in ('/fleet','/fleet/','/fleet.js','/fleet.css'):
            name, mime = {
                '/fleet.js': ('fleet.js','text/javascript'),
                '/fleet.css': ('fleet.css','text/css')
            }.get(self.path, ('fleet.html','text/html'))
            return self.send((HERE/name).read_bytes(),mime+'; charset=utf-8')
        if self.path=='/fleet/state':
            return self.send(fleet.snapshot())
        if self.path.startswith('/fleet/proof/'):
            name=urlsplit(self.path).path[len('/fleet/proof/'):]
            if FLEET_PROOF.fullmatch(name):
                root=(ROOT/'output'/'fleet').resolve()
                path=(root/name).resolve()
                if root.is_relative_to(ROOT) and path.is_relative_to(root) and path.is_file():
                    return self.send(path.read_bytes(),'image/png')
            return self.send({},code=404)
        if self.path in ('/','/terminal'):
            page=render_page()
            return self.send(page.encode(),'text/html; charset=utf-8')
        if self.path=='/state':
            return self.send(snapshot())
        url=urlsplit(self.path)
        if url.path in ('/pulse','/terminal/output'):
            params=parse_qs(url.query)
            offset=params.get('offset',['0'])[0]
            if not re.fullmatch(r'[0-9]{1,12}',offset):
                return self.send({},code=400)
            return self.send(snapshot(params.get('since',[None])[0],inline=True,
                                      job=params.get('job',[None])[0],offset=int(offset),
                                      terminal_only=url.path=='/terminal/output'))
        if self.path.startswith(('/video/','/replay/')):
            _,kind,run=self.path.split('/',2)
            return self.recording(run,video=kind=='video')
        if self.path.startswith('/assets/'):
            run,_,name=self.path[8:].partition('/')
            if RUN.fullmatch(run) and PICTURE.fullmatch(name):
                path=(RUNS/run/name).resolve()
                if path.is_relative_to(RUNS.resolve()) and path.is_file():
                    return self.send(path.read_bytes(),'image/png' if name.endswith('png') else 'image/jpeg')
        return self.send({},code=404)

    def do_POST(self):
        if (not self.local() or self.path not in ('/start','/speed','/fleet/order','/fleet/reset','/fleet/speed') or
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
            if self.path.startswith('/fleet/'):
                try:
                    return self.send(fleet.request(self.path,body))
                except ValueError as exc:
                    return self.send({'error':str(exc)},code=409)
            rate=checked_rate(body['rate'] if self.path=='/speed' else body.get('rate',1.))
        except (KeyError,TypeError,OverflowError,ValueError):
            return self.send({'error':'倍速范围为 0.10 到 4.00。'},code=400)
        if self.path=='/speed':
            with lock:
                if not state['busy'] or body.get('job')!=state['job']:
                    return self.send({'error':'本轮已结束。'},code=409)
                try:
                    send_rate(rate)
                except (ValueError,OSError):
                    return self.send({'error':'本轮正在保存记录。'},code=409)
            return self.send({'rate':rate})
        try:
            order=body['instruction'].strip()
            _,bed=parse_order(order)
        except (KeyError,TypeError,AttributeError,ValueError):
            return self.send({'error':'请输入一种药瓶和 1 或 2 号床，如「把糖浆瓶送到2号床」。'},code=400)
        with lock:
            if state['busy']:
                return self.send({'error':'当前任务尚未结束'},code=409)
            try:
                folder=new_run_directory(f'101_{bed}',category='dual_camera')
            except (OSError,ValueError):
                return self.send({'error':f'无法在 {RUNS} 创建本轮目录，请检查移动盘。'},code=500)
            job=folder.name
            state.update(busy=True,folder=folder,error=None,lines=[],order=order,exit_code=None,
                         speed=rate,job=job,pipe=None)
            gait=state['gait']
        threading.Thread(target=mission,args=(order,rate,gait,folder),daemon=False).start()
        return self.send({'accepted':True,'job':job,'rate':rate},code=202)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    add_gait_argument(parser)
    args=parser.parse_args()
    use_project_environment()
    state['gait']=args.gait
    fleet.gait=args.gait
    with ThreadingHTTPServer(('127.0.0.1',args.port),Console) as server:
        print(f'http://127.0.0.1:{server.server_port}/',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            fleet.close()
