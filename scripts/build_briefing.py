"""Rebuild the D-group slide deck from the local PPTX template and recorded runs."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_env import project_environment, PYTHON

if Path(sys.executable) != PYTHON or "XDG_CACHE_HOME" not in os.environ:
    os.execve(PYTHON, [str(PYTHON), "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
              project_environment(False))

import ctypes as C
import io
import json
from statistics import mean
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
from lxml import etree as ET
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

OUT = ROOT / "output/presentation/20261216"
TEMP = ROOT / ".tmp/briefing"
for folder in (OUT, TEMP, OUT/'svg', OUT/'media'):
    if not folder.resolve().is_relative_to(ROOT) or (folder.exists() and folder.stat().st_dev != ROOT.stat().st_dev):
        raise ValueError(folder)
    folder.mkdir(exist_ok=True, parents=True)
TEMPLATE = Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path("~/文档/ppt-model1.pptx").expanduser()
NAME = "D组_从药房到病床"
D = ROOT / 'output/delivery'
BLUE = D/'20261216T074928_330250Z_normal_blue_BED_02_101'
RED = D/'20261216T074928_883607Z_normal_red_BED_01_4601'
RUN = D/'20261216T074927_148537Z_acceptance'
FAULT = D/'20261216T075038_845234Z_faults'
WRONG = next(FAULT.glob('*wrong-box*'))
R = OUT/'renders'
trials = json.loads((RUN/'summary.json').read_text())['trials']
assert len(trials)==10 and all(t['passed'] and t['navigation_ok'] and t['loading_ok'] for t in trials)
assert json.loads((FAULT/'summary.json').read_text())['checks_passed']==8
def avg(k): return mean(t[k] for t in trials)
B = '000000'
T = '006865'
G = '4C5D67'
REDINK = 'A23121'
SOFT = 'A4CECB'
PAPER = 'F9F8F3'
NS_SVG = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
deck = Presentation(TEMPLATE)
# Keep the editable Slidesgo masters, layouts, artwork, notes master and themes.
for node in list(deck.slides._sldIdLst):
    deck.part.drop_rel(node.rId)
    deck.slides._sldIdLst.remove(node)
fonts=deck._element.find(qn('p:embeddedFontLst'))
if fonts is not None:
    deck._element.remove(fonts)
    for rel in list(deck.part.rels.values()):
        if rel.reltype.endswith('/font'):
            deck.part.drop_rel(rel.rId)
for rel in list(deck.part.package._rels.values()):
    if rel.reltype.endswith('thumbnail'):
        deck.part.package._rels.pop(rel.rId)
# The supplied 16:9 template uses the compact 10-inch canvas.
# Rescale only top-level transformations so nested group coordinates stay intact.
factor = 960/deck.slide_width.pt
for master in deck.slide_masters:
    for layout in [master, *master.slide_layouts]:
        for shp in layout.shapes:
            for el in shp._element.xpath('./p:spPr/a:xfrm/a:off|./p:spPr/a:xfrm/a:ext|./p:grpSpPr/a:xfrm/a:off|./p:grpSpPr/a:xfrm/a:ext'):
                for k,v in el.attrib.items():
                    if k in ('cx','cy','x','y'):
                        el.set(k,str(round(int(v)*factor)))
            for el in shp._element.xpath('.//a:rPr[@sz]|.//a:defRPr[@sz]'):
                el.set('sz',str(round(int(el.get('sz'))*factor)))
deck._element.set('embedTrueTypeFonts','0')
deck._element.set('saveSubsetFonts','0')
deck.slide_width,deck.slide_height = Pt(960),Pt(540)
meta = deck.core_properties
meta.title="从药房到病床"
meta.subject="UR5e 装药与 Go1 四足机器人配送仿真"
meta.author="D 组"
meta.last_modified_by="D 组"
meta.keywords="MuJoCo, UR5e, Go1, SLAM, A*"
meta.comments="仿真演示与验证。模板采用 Slidesgo 的 Oncology Breakthrough。"
meta.category="课程项目"
def box(x,y,w,h):
    return tuple(Pt(z) for z in [x,y,w,h])

def txt(sl,s,x,y,w,h,sz=23,color=B,bold=False,align='l',name=None):
    assert x>=0 and y>=0 and x+w<=960.1 and y+h<=540.1,(s,x,y,w,h)
    p=sl.shapes.add_textbox(*box(x,y,w,h))
    p.name=name or s[:48]
    f=p.text_frame
    f.auto_size=MSO_AUTO_SIZE.NONE
    f.word_wrap=False
    f.margin_left=f.margin_right=f.margin_top=f.margin_bottom=0
    f.vertical_anchor=MSO_ANCHOR.MIDDLE
    par=f.paragraphs[0]
    par.alignment={'c':PP_ALIGN.CENTER,'l':PP_ALIGN.LEFT,'r':PP_ALIGN.RIGHT}[align]
    par.space_before=par.space_after=Pt(0)
    r=par.add_run()
    r.text=s
    r.font.name='宋体'
    r.font.bold=bold
    r.font.size=Pt(sz)
    r.font.color.rgb=RGBColor.from_string(color)
    rpr=r._r.get_or_add_rPr()
    rpr.set('lang','zh-CN')
    rpr.set('altLang','en-US')
    for kind in ('a:ea','a:cs'):
        e=OxmlElement(kind);e.set('typeface','宋体');rpr.append(e)
    return p

def center(sl,s,y,sz=23,color=B,bold=False,x=50,w=860,h=40):
    return txt(sl,s,x,y,w,h,sz,color,bold,'c')

def playback(sl,caption,y,x,w):
    center(sl,caption,y,18,G,False,x,w,33)
    # A native play symbol marks the four video pages even in a static thumbnail.
    size=14
    offset=sum(18 if ord(c)>256 else 9 for c in caption)/2
    cue=sl.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,*box(x+w/2-offset-27,y+10,size,size))
    cue.rotation=90
    cue.fill.solid()
    cue.fill.fore_color.rgb=RGBColor.from_string(T)
    cue.line.fill.background()
    cue.shadow.inherit=False
    cue.name='视频标识'
def new(title=None,section=None,layout=20):
    sl=deck.slides.add_slide(deck.slide_layouts[layout-1])
    for shp in list(sl.shapes):
        e=shp._element
        e.getparent().remove(e)
    if title:
        # One modest chapter line, then a large, editable heading.
        txt(sl,section,67,24,760,30,18,T,True)
        txt(sl,title,65,52,864,56,33,B,True)
    return sl
talk=[]
def note(sl,secs,spoken,support=None):
    frame=sl.notes_slide.notes_text_frame
    s=f'建议用时 {secs} 秒\n\n{spoken}'
    if support:
        s+='\n\n'+support
    frame.text=s
    for p in frame.paragraphs:
        for r in p.runs:
            r.font.name='宋体';r.font.size=Pt(13)
            ea=OxmlElement("a:ea");ea.set("typeface","宋体");r._r.get_or_add_rPr().append(ea)
    talk.append((secs,spoken,support))

def desc(sh,caption):
    sh.name=caption
    sh._element.xpath('.//p:cNvPr')[0].set('descr',caption)

def pic(sl,path,x,y,w,h,caption,ax=.5,ay=.5):
    # PowerPoint native non-destructive cropping leaves original image data intact.
    p=sl.shapes.add_picture(str(path),*box(x,y,w,h))
    iw,ih=p.image.size
    scale=w/h/(iw/ih)
    if scale>1:
        p.crop_top=(1-1/scale)*ay
        p.crop_bottom=(1-1/scale)*(1-ay)
    elif scale<1:
        p.crop_left=(1-scale)*ax
        p.crop_right=(1-scale)*(1-ax)
    desc(p,caption)
    return p

def movie(sl,key,frame,x,y,w,label):
    path=OUT/'media'/(key+'.mp4')
    vid=cv2.VideoCapture(str(path))
    vid.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,poster=vid.read()
    vid.release()
    assert ok
    h=w*poster.shape[0]/poster.shape[1]
    stream=io.BytesIO(cv2.imencode('.png',poster)[1].tobytes())
    p=sl.shapes.add_movie(str(path),*box(x,y,w,h),poster_frame_image=stream,mime_type='video/mp4')
    desc(p,label)
    return p

# librsvg creates high-resolution PNG fallback images for older Office clients.
rsvg=C.CDLL('librsvg-2.so.2')
pix=C.CDLL('libgdk_pixbuf-2.0.so.0')
gob=C.CDLL('libgobject-2.0.so.0')
def method(lib,name,ret,*args):
    f=getattr(lib,name);f.restype=ret;f.argtypes=args;return f
vp=C.c_void_p
cs=C.c_char_p
handle=method(rsvg,'rsvg_handle_new_from_data',vp,cs,C.c_size_t,vp)
render=method(rsvg,'rsvg_handle_get_pixbuf',vp,vp)
savepix=method(pix,'gdk_pixbuf_savev',C.c_int,vp,cs,cs,vp,vp,vp)
free=method(gob,'g_object_unref',None,vp)
def vector(sl,key,x,y,w,h,content,caption):
    data=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(w*3)}" height="{int(h*3)}" '
          f'viewBox="0 0 {w} {h}"><title>{escape(caption)}</title>'
          f'<g stroke="#{G}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.3">'
          f'{content}</g></svg>').encode()
    name=f'{len(deck.slides):02d}-{key}'
    (OUT/'svg'/(name+'.svg')).write_bytes(data)
    uri=TEMP/(name+'.png')
    hd=handle(data,len(data),None);assert hd
    pb=render(hd);assert pb
    assert savepix(pb,os.fsencode(uri),b'png',None,None,None)
    free(pb);free(hd)
    p=sl.shapes.add_picture(str(uri),*box(x,y,w,h))
    desc(p,caption)
    part=Part(PackURI(f'/ppt/media/{name}.svg'),'image/svg+xml',sl.part.package,data)
    relid=sl.part.relate_to(part,RT.IMAGE)
    exts=ET.SubElement(p._element.xpath('.//a:blip')[0],qn('a:extLst'))
    ext=ET.SubElement(exts,qn('a:ext'),uri='{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
    svg=ET.SubElement(ext,'{'+NS_SVG+'}svgBlip',nsmap={'asvg':NS_SVG})
    svg.set(qn('r:embed'),relid)
    return p
def label(x,y,s,size=22,c=B,bold=False,anchor='middle'):
    fw='bold' if bold else 'normal'
    return (f'<text x="{x}" y="{y}" fill="#{c}" stroke="none" font-size="{size}" font-weight="{fw}" '
            f'font-family="SimSun, 宋体, Noto Serif CJK SC, serif" text-anchor="{anchor}">{escape(s)}</text>')
def path(d,c=G,w=2.3,fill="none",extra=""):
    col="none" if fill=="none" else "#"+fill
    return f'<path d="{d}" stroke="#{c}" stroke-width="{w}" fill="{col}" {extra}/>'
def circle(x,y,r,fill=SOFT,line=G,sw=2):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="#{fill}" stroke="#{line}" stroke-width="{sw}"/>'
def rect(x,y,w,h,fill,stroke=G,sw=2,rad=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="#{fill}" stroke="#{stroke}" stroke-width="{sw}"/>'
def arr(x1,y,x2,c=T):
    return path(f'M{x1} {y}H{x2}m-9 -6 9 6 -9 6',c,2.6)
def group(x,y,s,content):
    return f'<g transform="translate({x} {y}) scale({s})">{content}</g>'
def marker(x,y):
    return (rect(x,y,17,17,'FFFFFF',G,1.5,0)+rect(x+3,y+3,11,11,G,G,0,0)+
       path(f'M{x+5} {y+6}h4v5h3','FFFFFF',2))
def icon(kind):
    # Custom 100 x 100 line illustrations for the five stages.
    if kind==0:
        return (path('M10 29V12H28 M72 12H90V29 M10 71V88H28 M72 88H90V71',T,3.6)+
                rect(38,17,24,15,'5273AC',G,2)+path('M39 32V38Q29 41 29 49V76Q29 83 37 83H63Q71 83 71 76V49Q71 41 61 38V32Z',G,2.8,'FFFFFF')+
                path('M29 52H71V70H29Z',G,1.8,'DCEDE9')+path('M44 61H56M50 55V67',T,3)+path('M16 44H84',T,2,'none','stroke-dasharray="5 4"'))
    if kind==1:
        return (rect(5,79,41,10,'C0CECA',G,2.6,2)+path('M17 77L25 43Q28 34 37 38L42 43L35 77Z',G,2.5,'FFFFFF')+
              path('M24 38L58 10Q63 6 70 13L83 43L71 49L58 27L36 49Z',G,2.6,'FFFFFF')+
              circle(30,42,10)+circle(63,18,8)+circle(77,45,7)+
              path('M77 52V60 M68 81L62 70L66 60H88L92 70L86 81',G,3.5)+rect(71,69,12,18,SOFT,G,1.6,2))
    if kind==2:
        return (path('M8 34L76 34L93 18V60L75 78H8Z',G,2.8,'DCF1ED')+path('M8 34L26 18H93L76 34V78',G,2.8)+
            marker(5,26)+marker(69,26)+circle(43,59,21,T,T,1)+path('M33 59L40 66L54 50','FFFFFF',4))
    if kind==3:
        return (rect(7,10,86,80,'F8FCFB',G,2,4)+path('M31 89V40M63 10V62',G,5)+path('M17 65V33Q17 25 26 25H39Q48 25 48 34V68Q48 76 57 76H71Q81 76 81 66V39',T,3,'none','stroke-dasharray="5 4"')+
            circle(17,65,5,'FFFFFF',T,3)+circle(81,30,8,SOFT,T,2)+circle(81,30,2,T,T))
    return (path('M6 85V23M94 85V45M6 62H94M18 84V74H85V84',G,3)+
            rect(9,43,83,18,'FFFFFF',G,2)+rect(12,32,22,10,SOFT,G,2,4)+
            path('M38 61V38H79Q92 38 92 48V61Z',G,2,SOFT)+
            path('M60 18H80M70 8V28',T,5)+circle(18,85,5,'FFFFFF')+circle(85,85,5,'FFFFFF'))
def stages(legs,ht=65):
    s=''
    for j,title in enumerate(legs):
        y=24+ht*j
        if j<len(legs)-1:
            s+=path(f'M21 {y+15}v{ht-31}',SOFT,3)
        s+=circle(21,y,15,T,T,1)+label(21,y+7,str(j+1),19,'FFFFFF',True)
        s+=label(52,y+8,title,22,B,False,'start')
    return s


# 1. Title
sl=new(layout=1)
center(sl,'D 组    ·    未来病房配送仿真',94,22,T,True)
center(sl,'从药房到病床',152,58,B,True,h=88)
center(sl,'UR5e 机械臂装药与 Go1 四足机器人配送',249,27,h=54)
art=group(2,0,.76,icon(1))+arr(95,39,145)+group(165,0,.76,icon(2))+arr(260,39,310)+group(329,0,.76,icon(4))
vector(sl,'delivery',277,336,406,80,art,'机械臂装药、背筐交接和到床交付')
note(sl,10,'我们用一张蓝瓶订单，演示 UR5e 和 Go1 怎样配合，把药从取药台送到指定病床。整个过程在同一个 MuJoCo 场景里完成。')

# 2. Problem
sl=new('怎样把指定的蓝瓶送到 2 号床？','问题解读',17)
pic(sl,ROOT/'output/bottles/20261216T070823_672853Z_rgbd/lineup.png',57,133,382,252,'三类教学空瓶，右侧蓝瓶为本单目标')
pic(sl,R/'bed.png',520,133,382,252,'Go1 抵达目标病床的 MuJoCo 画面')
vector(sl,'order',448,216,63,85,arr(5,42,55),'从订单到交付')
center(sl,'三种瓶子里选对一瓶',394,22,B,True,44,406)
center(sl,'带药进入指定停靠区',394,22,B,True,507,408)
center(sl,'途中不能碰撞或掉瓶，抵达后还要停稳。',454,23,T,True)
note(sl,19,'订单只指定药品类别和床位。左边是三种教学空瓶，右边是蓝瓶送到 2 号床后的画面。中途碰撞、掉瓶，或者进错病房，都算失败。任务在床前停稳后结束。','任务依据为课程项目书第 4.4 节。右图是同场景复跑的独立展示视角。仿真中不使用患者信息。')

# 3. Framework
sl=new('一次配送分成五个模块','任务拆解',19)
art=''
for i,(title,output) in enumerate([('识别药瓶','给出抓取点'),('抓取装筐','放入瓶座'),('交接放行','下发床位'),('导航避障','进入停靠区'),('到床验收','确认送达')]):
    x=81+i*174
    art+=group(x-49,56,.98,icon(i))
    if i<4:art+=arr(x+57,103,x+115)
    art+=label(x,196,title,25,B,True)+label(x,234,output,20,G)
art+=path('M15 39V26H493V39 M540 39V26H839V39','7CA7A1',2.2)
art+=rect(197,5,118,34,'F5F4EF','F5F4EF',0)+label(256,29,'药房交接',21,T,True)
art+=rect(623,5,130,34,'F5F4EF','F5F4EF',0)+label(688,29,'病房配送',21,T,True)
vector(sl,'modules',51,139,858,249,art,'药房端识别、抓取、交接，随后导航避障和到床验收')
center(sl,'只有确认装药正确、机械臂退开，Go1 才能出发。',414,23,T,True,h=49)
note(sl,22,'先看两个机器人之间传什么信息。视觉给机械臂一个抓取点，机械臂把瓶子放进背筐。交接程序核对药品、落座和机械臂位置，随后只发送一次床位目标。最后由独立程序判定是否真的送达。','各阶段保留失败状态和原始观测。任务控制主要位于 scripts/run_handoff.py、handoff.py 和 run_delivery.py。')

# 4. Environment
sl=new('从药房出发，要绕过两道隔墙','环境与配置',20)
pic(sl,R/'hospital.png',65,126,507,356,'医院仿真俯视图，左为取药房，右侧是两间病房')
txt(sl,'16 × 10 米',605,140,310,55,35,T,True)
txt(sl,'一间药房，两间病房',605,201,317,35,22)
txt(sl,'两道隔墙形成 S 弯',605,246,319,35,22)
txt(sl,'两辆推车随试次换位',605,291,320,35,22)
txt(sl,'已知起点和床位',605,375,315,39,24,B,True)
txt(sl,'沿途地图由激光生成',605,418,323,34,22,T,True)
note(sl,20,'俯视图给我们看清整个环境。左侧为取药房，右侧两个房间各有一张床。两道错开的墙挡住视线，转角还有会随试次改变位置的静态推车。Go1 只拿到交接位的标称位姿和床前目标点，沿途要自己建图。','墙、病床、护理车和停靠区由项目脚本 scripts/hospital.py 搭建。三处门洞宽 1.6 米。课程允许使用已知地图，本次演示采用在线建图模式。')

# 5. Configuration
sl=new('两台机器人在药台前交接','环境与配置',17)
pic(sl,R/'pharmacy.png',418,125,476,357,'UR5e、两指夹爪和配有背筐的 Go1 共用一套仿真环境')
for j,(h,s) in enumerate([('UR5e 机械臂','2F-85 夹爪和腕部相机'),('宇树 Go1','12 个关节、背筐和雷达'),('Python + MuJoCo','OpenCV 处理相机图像')]):
    txt(sl,h,67,137+115*j,355,42,26,T,True)
    txt(sl,s,67,183+115*j,350,36,21)
note(sl,22,'机械臂负责取放，四足负责运送。两台机器人共享同一个物理场景，瓶子从接触夹持到落座，再到运输，全程保留刚体状态。我们给 Go1 装了背筐、防倒瓶座和四角标记，并在机械臂手腕上加了相机。','机器人原型来自 Google DeepMind 的 MuJoCo Menagerie。装配时调整了 Go1 足垫接触参数。三类空瓶取自 Mint 的 CC0 模型，补充教学封签、标签和简化碰撞体。详见 robots/README.md 和 scene/bottles/README.md。Python 3.13.12，MuJoCo 3.17.0，OpenCV 5.1.0，物理步长 2 毫秒，无 ROS 依赖。')

# 6. Detection and geometry
M1='模块一    药瓶识别'
M2='模块二    抓取装筐'
M3='模块三    交接放行'
M4='模块四    导航避障'
M5='模块五    到床验收'
sl=new('从瓶盖颜色找到瓶身抓取点',M1,19)
pic(sl,BLUE/'pickup_detection.png',62,142,464,203,'药台相机识别三色封签，右侧为蓝色目标',ay=.368)
txt(sl,'先找蓝色封签，再按瓶高排除误检',62,359,505,41,22,B,True)
art=rect(83,23,52,47,'3C59A5','29416D',2,6)+rect(97,4,24,25,'3C59A5','29416D',2)+path('M86 71Q54 80 54 109V218Q54 235 72 235H146Q164 235 164 218V109Q164 80 132 71Z',G,2.5,'FBFCFF')
art+=rect(55,120,108,68,'DDEAE9',T,1,0)+path('M31 145H187',T,2.6,'none','stroke-dasharray="5 5"')+circle(109,145,6,T,T,1)
art+=path('M187 145H217M217 145V235M189 235H232M210 154L217 145L224 154 M210 226L217 235L224 226',T,2.2)
art+=label(234,196,'31 mm',22,T,True,'start')+label(236,137,'夹持点',21,B,True,'start')
art+=path('M4 235H200',G,2)+label(111,272,'蓝瓶侧视示意',19,G)
vector(sl,'grip-height',566,120,332,280,art,'蓝色滴眼液瓶的夹持中心距瓶底 31 毫米')
center(sl,f'十轮仿真中，药瓶中心的平均平面定位误差为 {avg("vision_mm"):.2f} 毫米。',428,22,T,True,h=52)
note(sl,26,'药台相机先按订单找蓝色封签。只看颜色会把相似色块也算进去，所以还要检查封签尺寸、圆度和瓶高。通过深度和相机标定得到瓶顶中心，再向下移到直筒段。蓝瓶高 81 毫米，夹持点距瓶底 31 毫米。','只接受唯一候选，缺失或多个目标都中止。该轮封签中心约为 (484.5, 205.3) 像素，瓶高 80.97 毫米。平面误差由正式十轮 vision_mm 与真值核对，只代表标定好的仿真环境。项目依靠封签分类，没有读取药品名称。')

# 7. Grasp video
sl=new('UR5e 抓起蓝瓶，放进背筐',M2,20)
movie(sl,'pick',155,60,131,607,'播放蓝瓶装药录像')
vector(sl,'arm-motion',694,142,226,286,stages(['移到瓶子上方','下降并夹紧','试抬后对准筐','放药并退开'],75),'机械臂抓取与装筐动作顺序')
playback(sl,'装药录像  ·  约 13 秒  ·  1.33 倍速',477,49,625)
note(sl,23,'点击画面播放装药录像。注意右边的小窗会切换相机。机械臂先到瓶子正上方，沿竖直方向接近，闭合后短距离试抬，确认受力才向背筐移动。松爪后，它必须退出交接区域。','装药录像取自蓝瓶 2 号床订单，种子 101，约 1.33 倍速。预抓点高于抓取点 14 厘米，比较相差 180° 的夹爪方向，选择关节运动较小的可达解。阻尼雅可比逆解和关节三次插值生成分段动作。')

# 8. Physical hold
sl=new('夹爪合上，瓶子也跟着起来了吗？',M2,17)
pic(sl,R/'grip.png',62,130,431,331,'蓝瓶试抬特写，左右指垫夹持瓶身')
txt(sl,'先查两侧受力',526,129,364,42,25,T,True)
txt(sl,'左右指垫须夹住同一个瓶子',526,174,389,34,21)
txt(sl,'再试抬 6 厘米',526,238,365,42,25,T,True)
txt(sl,'抬高后复查两侧接触',526,283,365,34,21)
txt(sl,'本次蓝瓶实际升高',526,359,378,34,21,B,True)
txt(sl,'57.71 毫米',526,393,373,58,33,T,True)
note(sl,26,'闭合夹爪可能夹空，也可能只擦到瓶身。程序先检查两边指垫是否同时压在同一瓶上，再试抬。这个蓝瓶样例里，夹点升高 60.04 毫米。独立验收记录显示，药瓶本身升高了 57.71 毫米。','接触对象编号和法向力来自 MuJoCo。单个有效接触超过 0.005 N，闭合 0.65 秒后试抬，保持 0.22 秒。控制器要求夹点抬高至少 40 毫米且双侧仍受力，松开前再检查。验收单独核对订单瓶子的真实抬升。')

# 9. Eye-in-hand
sl=new('背筐位置有偏差，机械臂怎样对准？',M2,19)
for i,(src,capt) in enumerate([(BLUE/'tray_recheck.png','固定相机先找筐'),(R/'wrist.png','腕部相机靠近背筐'),(BLUE/'tray_wrist.png','识别四角标记与中心')]):
    x=53+i*292
    pic(sl,src,x,137,269,218,capt,ay=.6)
    center(sl,capt,367,21,B,True,x-8,285)
    if i!=2:vector(sl,'next'+str(i),x+271,223,20,42,path('M3 9L15 21L3 33',T,3),'相机观测顺序')
center(sl,'两次定位相差超过 5 毫米或 3°，本轮装药中止。',432,22,T,True,h=48)
note(sl,29,'每次装筐位置会有偏差。固定相机找到大致位置后，机械臂把腕部相机移到筐上方。右图是腕部视角，四角的 ArUco 码给出参照。结合相机深度和机器人关节位置，就能算出筐底中心与下放方向。','放置控制不读取背筐世界坐标。至少两个有效码，PnP 估姿后用深度拟合平面。曾遇到曲面标签被误认成标记，因此增加边长与角度校验。两个视角超出容差时中止本轮。理想仿真下十轮腕部测筐平均平面误差约 0.04 毫米。')

# 10. State machine
sl=new('什么时候可以让 Go1 出发？',M3,17)
pic(sl,R/'go1.png',64,129,404,304,'蓝瓶落座，四足在药房等待放行')
a=stages(['Go1 已在交接位停稳','机械臂已放药并退开','筐内相机连续确认蓝瓶'],70)
a+=path('M21 179V222H59',T,2.8)+path('M50 215L59 222L50 229',T,2.8)+label(75,231,'下发 2 号床目标',24,T,True,'start')
vector(sl,'handoff',507,145,391,254,a,'交接状态机依次确认停稳、机械臂退开和正确装药')
center(sl,'任一条件未通过，Go1 留在药房。',444,24,T,True,h=48)
note(sl,22,'交接时两台机器人不能同时运动。Go1 先停稳，机械臂才能开始装药。机械臂退开之后，筐内相机要连续确认正确药品在瓶座内。全部条件通过，才发出一次导航命令。','停稳要求持续 0.40 秒，使用四足接触和机身仿真状态。验货需要至少 3 帧，覆盖至少 0.25 秒，并检查连续性和中心漂移。超时会拒绝放行并记录原因。')

# 11. Counterexample
sl=new('试抬成功，为什么还要验货？',M3,20)
for i,(folder,title,accent) in enumerate([(BLUE,'蓝瓶落座，允许出发',T),(WRONG,'红瓶落座，拒绝出发',REDINK)]):
    x=80+423*i
    pic(sl,folder/'basket_final.png',x,126,375,264,title,ay=1)
    center(sl,title,396,23,accent,True,x-16,407,42)
center(sl,'两次订单都要求蓝瓶，两次夹爪都通过了试抬。',447,22,B,True,h=45)
note(sl,21,'左边是正确订单，右边故意让夹爪去拿红瓶。红瓶同样被稳稳夹起，所以夹持检查通过了。但筐内相机看到的封签和订单不符，Go1 没有出发。试抬回答夹得稳不稳，验货回答拿得对不对。','右图为独立故障组 wrong-box，验货超时，未发送床位命令。两次结果分别来自蓝瓶样例与故障组第 5 项，不合并计入正常配送统计。')


# 12. Actual laser mapping video
sl=new('Go1 边走边画出走廊',M4,19)
movie(sl,'scan',325,58,116,546,'播放激光 SLAM 建图录像')
txt(sl,'二维激光 SLAM',635,123,293,42,26,T,True)
txt(sl,'每秒扫描 10 次',635,177,293,37,22)
txt(sl,'每次 360 束，最远 6 米',635,218,318,37,21)
art=''
for i,(c,info) in enumerate([('619DCA','激光射线'),('00846B','已走轨迹'),('B17B0C','A* 规划路线')]):
    y=18+i*48
    art+=path(f'M5 {y}H50',c,5)+label(69,y+8,info,22,B,False,'start')
vector(sl,'scan-key',635,290,277,142,art,'蓝色为激光，绿色为轨迹，黄色为规划路线')
playback(sl,'2 号床建图录像  ·  约 16 秒  ·  3 倍速',482,47,568)
note(sl,25,'点击播放激光录像。开始时，机器狗只能看到药房和门口。射线经过的地方记为空闲，打到墙上的位置记为障碍，墙后继续保持未知。走过两个转角以后，通往 2 号病房的走廊才逐步成形。','二维激光由 MuJoCo 的 mj_multiRay 模拟，使用传感器安装位姿求交，只检测医院实体几何。测距噪声标准差为 3 毫米，栅格边长为 5 厘米。默认导航不读取机身世界坐标修正定位。')

# 13. Same-scan odometry comparison
sl=new('用激光回波修正行走中的定位漂移',M4,17)
a=''
for i,(t,c) in enumerate([('速度积分预测',G),('激光点云配准',G),('修正位置和朝向',T)]):
    a+=label(136+i*287,33,t,23,c,True)
    if i<2:a+=arr(246+287*i,24,307+287*i)
vector(sl,'localization',52,120,858,47,a,'由局部速度作预测，通过点到线 ICP 对准先前观测，再修正位姿')
txt(sl,'十轮末帧平均定位误差',67,188,675,40,24,B,True)
a=''
for i,(name,key,c) in enumerate([('只用里程计','slam_last_odom_xy_mm','73858F'),('激光 SLAM','slam_last_xy_mm',T)]):
    v=avg(key)/10
    y=39+i*68
    a+=label(133,y+8,name,21,B,False,'end')+rect(154,y-13,v*12.8,26,c,c,0,0)
    a+=label(172+v*12.8,y+10,f'{v:.2f} 厘米',25,c,True,'start')
a+=path('M154 15V133','95A6A9',1.6)
vector(sl,'drift',66,238,845,147,a,'相同轨迹的末帧定位误差，纯里程计 39.38 厘米，激光 SLAM 1.06 厘米')
center(sl,'同一段行走、同一组观测，十轮的定位误差都减小了。',415,22,T,True,h=48)
note(sl,28,'只靠速度和角速度积分，每一步的小误差会累积。我们用点到线 ICP，把新扫到的墙面与已有点图对齐。每次行走同时记录两条估计轨迹。十轮最后一次扫描时，平均平面误差从 39.38 厘米降到 1.06 厘米。','两条估计轨迹共享相同的带噪局部观测，只有激光修正的估计参与控制。真值用于独立评分。这里没有单独跑十轮纯里程计导航，也不能用这个结果推算纯里程计的送达率。当前方法没有回环优化或全局重定位。')

# 14. Replanning
sl=new('转过墙角，A* 怎样更新路线？',M4,20)
for i,(file,what) in enumerate([('slam_first.png','出发时，虚线穿过未知区'),('slam_corridor.png','发现隔墙后，路线绕过墙角')]):
    x=49+450*i
    scene=pic(sl,BLUE/file,x,130,409,243,what)
    scene.crop_top=86/640
    scene.crop_bottom=56/640
    scene.crop_left=42/960
    scene.crop_right=1-scene.crop_left-498*409/243/960
    center(sl,what,382,21,B,True,x-9,427,37)
vector(sl,'replan',462,224,37,46,arr(3,22,32),'新观测触发重规划')
center(sl,'先确认前方 55 厘米可走，发现路线被挡就重新规划。',434,22,T,True,h=50)
note(sl,24,'起步时只知道目标方向。A* 可以在未知区域里先画一条候选路线，图里用黄色虚线表示。Go1 真正迈步前会检查近处地面，发现新墙挡住路线时就重新搜索。十轮共进行了 314 次重规划。','采用八邻域 A*，禁止斜穿障碍夹角。障碍外扩约 52.5 厘米，靠墙和未知格都有额外代价。局部观测检查保留一格采样容差。十次首次规划和 314 次改道合计 324 次。')

# 15. Gait
sl=new('Go1 怎样迈步走完规划路线？',M4,19)
movie(sl,'walk',365,58,132,590,'播放红瓶配送至 1 号床的行走录像')
txt(sl,'对角步态',675,131,242,41,26,T,True)
a=''
for i in range(2):
    x=55+137*i
    a+=rect(x-19,20,38,91,'DBE7E3',G,2,12)
    a+=path(f'M{x-7} 34l7 -7 7 7',G,2.5)
    for j in range(4):
        xx=x+(-37 if j%2==0 else 37)
        yy=33+(j//2)*66
        a+=path(f'M{x} {yy}H{xx}',G,2)
        clr=T if ((j==0 or j==3) ^ bool(i)) else 'FFFFFF'
        a+=circle(xx,yy,9,clr,T,2)
a+=arr(104,65,139)
a+=label(126,143,'实心点为摆动腿',19,G)
vector(sl,'trot',670,184,251,154,a,'两组对角腿交替摆动，示意各自处于摆动相的时刻')
txt(sl,'四条腿交替支撑',675,348,274,34,21)
txt(sl,'逆解驱动 12 个关节',675,390,281,34,21)
playback(sl,'1 号床配送录像  ·  约 21 秒  ·  3 倍速',468,53,600)
note(sl,27,'这里切换到红瓶送往 1 号床的订单。点击视频看 Go1 转弯。跟踪器把路线变成前进和转向速度，再规划脚掌轨迹。右前腿和左后腿一组，另一组错开半个周期。四条腿共 12 个关节，靠脚与地面的接触向前走。','路径跟踪 100 Hz，关节反馈 500 Hz，步态周期 0.22 秒，支撑相 63%。两幅图表示不同对角腿处于摆动相的时刻，中间也有四足同时支撑的阶段。步态与单腿逆解由项目代码实现，无训练策略或机身平移接口。')

# 16. Failed stop
sl=new('走廊封死后，Go1 真的停住了吗？',M4,20)
movie(sl,'blocked',96,58,126,510,'播放封路与停车测试')
txt(sl,'首次测试',606,134,314,39,24,B,True)
txt(sl,'判定无路时仍在移动',606,175,320,35,21)
txt(sl,'0.43 米/秒',606,214,320,46,29,REDINK,True)
txt(sl,'修改后',606,298,315,39,24,B,True)
txt(sl,'持续发送 1 秒零速指令',606,338,327,35,21)
txt(sl,'低于 0.001 米/秒',606,378,343,48,26,T,True)
playback(sl,'封路复验  ·  约 11 秒  ·  原速',475,51,524)
note(sl,26,'点击播放。出发时隔板被墙角挡住，约 9.7 秒后才确认无路。第一次程序算出无路就结束仿真，机器人还在向前走。我们让它持续接收一秒零速指令，并检查末速，才确认这次确实停住了。','对照两次 blocked 运行，首次存档编号 20261216T074755_981070Z，复验为 20261216T075039_606768Z。停车是正确的失败处理，本轮配送未送达，不计入正常十轮。')

# 17. Delivery conditions
sl=new('进入床边圆圈，就算送达了吗？',M5,19)
pic(sl,R/'seat.png',55,128,450,338,'到站的 Go1、蓝瓶和蓝色停靠区')
pic(sl,BLUE/'basket_arrival.png',539,129,149,112,'抵达 2 号床时的随筐相机画面')
txt(sl,'到对床位',709,139,226,40,23,B,True)
txt(sl,'蓝瓶仍在筐内',709,183,229,35,21)
txt(sl,'在半径 22 厘米内',540,267,379,37,22)
txt(sl,'连续停稳 0.75 秒',540,308,382,37,22)
txt(sl,'十轮平均停靠偏差',540,374,378,33,21,B,True)
txt(sl,f'{avg("stop_error_mm")/10:.2f} 厘米',540,411,366,52,31,T,True)
note(sl,23,'到站必须同时满足三件事。进的是订单指定的床位，药瓶还在筐里，机身也已经连续停稳。十轮中，实际停住的位置到停靠点平均相差 7.89 厘米。这个数描述停车位置，和前面的定位误差含义不同。','评测程序每个物理步检查碰撞和掉落。到床后要求连续 0.75 秒保持线速度不超过 0.04 米每秒、角速度不超过 0.10 弧度每秒、倾角不超过 10°，且瓶底着座。仿真真值用于停稳、接触与结果验收。')

# 18. Statistics
sl=new('十次独立仿真，十次送达','整体验收',17)
center(sl,'更换药瓶、床位和推车位置，两间病房各送五次。',117,22,B,False,h=40)
art=''
for j,(col,title) in enumerate([('loading_ok','正确装药'),('navigation_ok','导航到床'),('passed','完整配送')]):
    x=136+276*j
    count=sum(int(t[col]) for t in trials)
    art+=label(x,36,title,24,B,True)+label(x,102,f'{count} / 10',48,T,True)
    if j<2: art+=path(f'M{x+138} 10V108','B1C5BF',1.9)
vector(sl,'acceptance',68,180,824,120,art,'装药、导航和完整配送三个阶段均通过十轮验收')
a=''
sh=avg('handoff_s')/avg('sim_duration_s')*802
a+=rect(4,5,sh,45,'A4CECB','A4CECB',0,0)+rect(4+sh,5,802-sh,45,'D4DDCA','D4DDCA',0,0)
a+=label(4+sh/2,36,'装药 17.09 秒',21,B,True)+label(4+sh+(802-sh)/2,36,'导航 53.88 秒',21,B,True)
vector(sl,'time',75,328,810,58,a,'十轮平均仿真用时构成，装药到放行 17.09 秒，导航 53.88 秒')
center(sl,'平均仿真用时 70.97 秒，无重试、无人工干预。',410,23,T,True,h=48)
note(sl,24,'我们预先配置十个种子，覆盖三种药瓶、两张床和不同推车位置。每轮从复位开始，装药、导航、整单分别计分。十轮全部一次送达，平均用时约 71 仿真秒，大约四分之三时间花在路上。','正式批次为 20261216T074927_148537Z_acceptance，种子 4601 到 4610，红瓶 4 次、绿瓶和蓝瓶各 3 次。十轮无碰撞、掉瓶、重试或人工干预。这个结果只代表已测试的场景，无法推出真实医院环境的成功率。')

# 19. Fault cases
sl=new('八种故障下，系统如何响应？','故障验证',19)
art=''
for j,(when,issue,reaction) in enumerate([('出发前','错装药瓶、遮挡筐码或腕部相机','拒绝放行'),('行走中','走廊封闭、激光断流','停车并报错'),('全程验收','碰撞、掉瓶、送错病床','判定失败')]):
    y=46+95*j
    art+=circle(21,y,16,'D5E8E4',T,1.8)+label(21,y+7,str(j+1),20,T,True)+label(52,y+8,when,23,B,True,'start')
    art+=label(189,y+8,issue,21,B,False,'start')+arr(557,y,637)+label(670,y+8,reaction,23,REDINK if j==2 else T,True,'start')
    if j<2:art+=path(f'M5 {y+47}H816','BBC9C4',1.4)
vector(sl,'failures',68,123,824,286,art,'三项交接异常拒绝放行，两项导航异常停车，三项物理或目的地错误判为失败')
center(sl,'八项故障均触发预期处理，单独统计。',426,23,T,True,h=45)
note(sl,22,'正常订单全部成功后，我们另外主动制造八种故障。装错瓶或看不清筐时不能放行，发现无路或丢失激光时要停车。碰撞、掉瓶和送错床，必须被验收程序识别。八项结果都符合预期。','碰撞和掉瓶在运输期间持续检测，表中按响应类型汇总。为单独测试碰撞判定，故障用例在首次规划后强制直行。其余订单保留在线重规划。原始记录在 output/delivery/20261216T075038_845234Z_faults/summary.json。')

# 20. Original thanks layout with readable credits
sl=new(layout=21)
for shape in deck.slide_layouts[20].shapes:
    if not shape.is_placeholder and shape.has_text_frame and 'CREDITS' in shape.text:
        el=shape._element
        el.getparent().remove(el)
for rel in list(deck.slide_layouts[20].part.rels.values()):
    if rel.is_external:
        deck.slide_layouts[20].part.drop_rel(rel.rId)
center(sl,'谢谢大家',99,50,B,True,h=81)
center(sl,'欢迎提问',188,26,T,True,h=46)
center(sl,'本次验证覆盖平地与静态障碍，移动人群仍待测试。',268,22,B,False,h=42)
center(sl,'机器人模型来自 MuJoCo Menagerie，空瓶模型来自 Mint。',341,18,B,False,h=34)
center(sl,'Codex 辅助编程、仿真复核和汇报制作。',380,18,B,False,h=34)
center(sl,'模板设计  Slidesgo     图形资源  Flaticon、Freepik',431,18,G,False,h=34)
note(sl,12,'我们在仿真里验证了从看见药瓶、抓放交接到自主建图、到床停稳的过程。下一步值得验证的是移动人群下的避障。谢谢大家，欢迎提问。','直接复用 Google DeepMind MuJoCo Menagerie 的 UR5e、Robotiq 2F-85、Unitree Go1 及 Mint CC0 空瓶外观。项目新增或调整医院场景、接触参数、相机、背筐、感知、步态、SLAM、规划和验收逻辑。Codex 辅助实现、运行与检查程序，并整理汇报。模板取自 Slidesgo 的 Oncology Breakthrough，原模板图标由 Flaticon 提供，图形及图片资源来自 Freepik。演示中的流程图另行绘制。Yhand Mini 为独立实物实验，本次统计仅限 MuJoCo 仿真。')


def save():
    assert len(deck.slides)==len(talk)==20
    out=OUT/(NAME+'.pptx')
    deck.save(out)
    # Offer the actual vector illustrations separately for editing or reuse.
    with ZipFile(out) as z, ZipFile(OUT/'框架图与图表.zip','w',compression=ZIP_DEFLATED) as graphs:
        for part in sorted(z.namelist()):
            if part.endswith('.svg'):
                graphs.writestr(Path(part).name,z.read(part))
    print(out,len(talk),'pages',sum(a[0] for a in talk),'seconds')

if __name__ == '__main__':
    save()
