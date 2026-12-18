"""Export a local briefing deck to a static PDF in the project, via headless Impress."""
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_env import project_environment

def use_video_posters(source, target):
    """Freeze the chosen poster inside a temporary export copy instead of letting
    Impress replace it with a frame selected at a platform-dependent timestamp.
    """
    with ZipFile(source) as z, ZipFile(target,'w',compression=ZIP_DEFLATED) as out:
        for name in z.namelist():
            if name.endswith('.mp4'):
                continue
            data=z.read(name)
            if re.fullmatch(r'ppt/slides/slide[0-9]+\.xml',name) and b'<a:videoFile' in data:
                data=re.sub(b'<p:timing>.*?</p:timing>', b'',data,flags=re.S)
                data=re.sub(b'<a:hlinkClick [^>]+action="ppaction://media"[^>]*/>', b'',data)
                data=re.sub(b'<p:nvPr><a:videoFile.*?</p:nvPr>', b'<p:nvPr/>',data,flags=re.S)
                assert b'videoFile' not in data and b'p14:media' not in data
                ET.fromstring(data)
            if name.endswith('.rels') and b'.mp4' in data:
                data=re.sub(b'<Relationship [^>]*[.]mp4"[^>]*/>',b'',data)
                ET.fromstring(data)
            out.writestr(name,data)

def export(source, out):
    env = project_environment(False)
    base = (ROOT / '.tmp' / 'briefing').resolve()
    out = out.resolve()
    for directory in (base, out):
        if not directory.is_relative_to(ROOT):
            raise ValueError(directory)
        directory.mkdir(exist_ok=True, parents=True)
    env.update(HOME=str(base), SAL_USE_VCLPLUGIN='svp', GSETTINGS_BACKEND='memory',
               XDG_RUNTIME_DIR=str(base), OOO_DISABLE_RECOVERY='1')
    temp=base/'print'/source.name
    temp.parent.mkdir(exist_ok=True)
    if temp.resolve()==source.resolve():
        raise ValueError(source)
    use_video_posters(source,temp)
    subprocess.run(['soffice', '-env:UserInstallation='+(base/'lo-profile').as_uri(),
                    '--headless','--norestore','--convert-to','pdf:impress_pdf_Export','--outdir',
                    out, temp], env=env, check=True, cwd=ROOT, timeout=150)
    pdf = out / (source.stem+'.pdf')
    if not pdf.exists():
        raise FileNotFoundError(pdf)
    return pdf

if __name__ == '__main__':
    export(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]))
