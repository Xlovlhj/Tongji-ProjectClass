"""Package recorded measurements and optical frames. Standalone export needs only Python."""
import base64
import json
from pathlib import Path


def image(root, name):
    path=(root/name).resolve()
    if root.resolve() not in path.parents or path.suffix not in ('.jpg','.png'):
        raise ValueError("Invalid image path")
    kind='jpeg' if path.suffix=='.jpg' else 'png'
    return f'data:image/{kind};base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def video(root,r):
    import cv2
    import numpy as np
    writer=cv2.VideoWriter(str(root/'dual.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(1040,480))
    if not writer.isOpened():
        raise RuntimeError("MP4 writer unavailable")
    try:
        chart=None
        maps=[n for n in r['navigation'] if n.get('map')]
        i=0
        for idx,frame in enumerate(r['frames']):
            panel=np.zeros((480,1040,3),np.uint8)
            if frame.get('w'):
                panel[:,:640]=cv2.imread(str(root/frame['w']))
            else:
                while i<len(maps) and maps[i]['t']<=frame['t']:
                    n=maps[i]
                    chart=cv2.imread(str(root/n['map']))
                    x,y=np.rint((np.array([n['x'],n['y']])-r['grid_origin'])/r['cell_m']).astype(int)
                    cv2.circle(chart,(x,279-y),5,(60,210,255),-1)
                    i+=1
                if chart is not None:
                    panel[16:464,:640]=cv2.resize(chart,(640,448))
            panel[90:390,640:]=cv2.imread(str(root/frame['b']))
            cv2.putText(panel,f"{frame['t']:.1f} s   {frame['phase']}",(654,60),0,.7,(200,255,235),1,16)
            end=r['frames'][idx+1]['t'] if idx+1<len(r['frames']) else r['sim_s']+1
            for _ in range(max(0,round(end*10)-round(frame['t']*10))):
                writer.write(panel)
    finally:
        writer.release()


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


def export(root,web=True,mp4=False):
    root=Path(root)
    raw=json.loads((root/'result.json').read_text(encoding='utf8'))
    if not raw['frames']:
        raise ValueError("Rerun with --web to capture RGB frames")
    if mp4:
        video(root,raw)
    if not web:
        return
    data=metadata(root,raw)
    for f in data['frames']+data['navigation']+[data]:
        for key in ('w','b','map','top','input','selected','tray','check','arrival'):
            if key in f:
                f[key]=image(root,f[key])
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    output=root/'demo.html'
    output.write_text(render_page(payload),encoding='utf8')
    print(output)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--video',action='store_true')
    args=parser.parse_args()
    export(args.directory,mp4=args.video)
