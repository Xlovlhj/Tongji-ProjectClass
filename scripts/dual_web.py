"""Package recorded measurements and optical frames. Standalone export needs only Python."""
import base64
import json
from pathlib import Path


def _image_path(root, name):
    path=(root/name).resolve()
    if root.resolve() not in path.parents or path.suffix not in ('.jpg','.png'):
        raise ValueError("Invalid image path")
    return path


def image(root, name):
    path=_image_path(root,name)
    kind='jpeg' if path.suffix=='.jpg' else 'png'
    return f'data:image/{kind};base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def _panels(root,r,fps):
    """Sample recorded exposures on the simulation clock, including a final one-second hold."""
    import cv2
    import numpy as np

    def read(name):
        pic=cv2.imread(str(_image_path(root,name)))
        if pic is None:
            raise ValueError(f"无法读取录像帧 {name}")
        return pic

    frames,nav=r['frames'],r.get('navigation',[])
    chart=None
    trail=[]
    i=0

    def point(x,y):
        col,row=np.rint((np.array([x,y])-r['grid_origin'])/r['cell_m']).astype(int)
        return col,chart.shape[0]-1-row

    for idx,frame in enumerate(frames):
        final=idx==len(frames)-1
        end=r['sim_s']+1 if final else frames[idx+1]['t']
        count=round(end*fps)-round(frame['t']*fps)
        if count<=0:
            continue
        panel=np.full((720,1280,3),(30,21,13),np.uint8)
        if frame.get('w'):
            feed=read(frame['w'])
            name='WRIST'
        else:
            while i<len(nav) and nav[i]['t']<=frame['t']:
                sample=nav[i]
                if sample.get('map'):
                    chart=read(sample['map'])
                    plan=[point(*xy) for xy in sample.get('path',[])]
                    if len(plan)>1:
                        cv2.polylines(chart,[np.int32(plan)],False,(112,206,255),1,cv2.LINE_AA)
                if chart is not None:
                    trail.append(point(sample['x'],sample['y']))
                i+=1
            if chart is None:
                raise ValueError("缺少导航阶段的地图帧")
            feed=chart.copy()
            cv2.polylines(feed,[np.int32(trail)],False,(214,245,101),2,cv2.LINE_AA)
            cv2.circle(feed,trail[-1],5,(60,210,255),-1,cv2.LINE_AA)
            feed=cv2.copyMakeBorder(feed,10,10,0,0,cv2.BORDER_CONSTANT,value=(30,21,13))
            name='SLAM'
        panel[92:692,24:824]=cv2.resize(feed,(800,600))
        if frame.get('top'):
            panel[48:348,856:1256]=cv2.resize(read(frame['top']),(400,300),interpolation=cv2.INTER_AREA)
            cv2.putText(panel,'OVERHEAD',(856,34),0,.6,(229,219,206),1,cv2.LINE_AA)
        panel[392:692,856:1256]=read(frame['b'])
        cv2.putText(panel,'BASKET',(856,378),0,.6,(229,219,206),1,cv2.LINE_AA)
        cv2.putText(panel,f"{name}   /   {r.get('bed','')}   /   {frame['t']:.1f} s",
                    (24,37),0,.7,(127,250,194),2,cv2.LINE_AA)
        stage=frame['phase'] if not final else ('PASS' if r.get('passed') else r.get('failure') or 'STOP')
        cv2.putText(panel,stage,(24,73),0,.75,(245,241,236),1,cv2.LINE_AA)
        for _ in range(count):
            yield panel


def video(root,r):
    """Publish the H.264 file only after the encoder has closed it successfully."""
    import imageio_ffmpeg
    import subprocess
    temp=root/'dual.partial.mp4'
    fps=10
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-loglevel','error','-y',
         '-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r',str(fps),'-i','pipe:0',
         '-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','19',
         '-threads','4','-movflags','+faststart',str(temp)]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
            for panel in _panels(root,r,fps):
                process.stdin.write(panel)
        if process.returncode:
            raise RuntimeError(f"MP4 编码失败，退出码 {process.returncode}")
        temp.replace(root/'dual.mp4')
        print(root/'dual.mp4',flush=True)
    finally:
        temp.unlink(missing_ok=True)


def metadata(root,raw):
    fields='run_id seed bed timing handoff_only passed failure loading_ok sim_s frames events goals navigation cell_m grid_origin surface grasp observations travel_m goal_error_est_m arrival_ok'
    data={k:raw[k] for k in fields.split() if k in raw}
    if raw.get('gait') and not raw.get('handoff_only'):
        data['gait']={k:v for k,v in raw['gait'].items() if k in ('mode','inferences')}
    elif raw.get('navigation') and not raw.get('handoff_only'):
        # Older complete runs used the analytic gait and did not save its name.
        data['gait']={'mode':'analytic','inferences':0}
    data['qwen']={k:v for k,v in raw['qwen'].items() if k in ('instruction','model','decision','status','elapsed_s','candidate_count')}
    data['checks']=[dict(t=c['stamp_s'],ok=c['ok']) for c in raw['checks']]
    for key,path in [('input','qwen_input.jpg'),('selected','selected.png'),('tray','tray_loaded_view.png'),
                     ('check','basket_check.png'),('arrival','arrival.png')]:
        if (root/path).is_file():
            data[key]=path
    return data


def render_page(payload='null'):
    here=Path(__file__).resolve().parent
    html=(here/'dual_demo.html').read_text(encoding='utf8')
    css=(here/'ward_ui.css').read_text(encoding='utf8')
    js=(here/'ward_ui.js').read_text(encoding='utf8')
    return (html.replace('/*__WARD_CSS__*/',css)
                .replace('/*__WARD_JS__*/',js)
                .replace('__RECORD__',payload))


def _webpage(root,raw):
    data=metadata(root,raw)
    # Inlining must leave the original paths available to the video encoder.
    for key in ('frames','navigation'):
        data[key]=[dict(item) for item in data[key]]
    for f in data['frames']+data['navigation']+[data]:
        for key in ('w','b','map','top','input','selected','tray','check','arrival'):
            if key in f:
                f[key]=image(root,f[key])
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    output=root/'demo.html'
    temp=root/'demo.partial.html'
    try:
        temp.write_text(render_page(payload),encoding='utf8')
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(output,flush=True)


def export(root,web=True,mp4=False):
    root=Path(root)
    raw=json.loads((root/'result.json').read_text(encoding='utf8'))
    if not raw.get('frames'):
        raise ValueError("Rerun with --web to capture RGB frames")
    if web:
        _webpage(root,raw)
    if mp4:
        video(root,raw)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--video',action='store_true')
    args=parser.parse_args()
    export(args.directory,mp4=args.video)
