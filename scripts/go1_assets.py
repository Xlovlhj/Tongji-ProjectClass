"""Install the pinned Menagerie Go1 with its upstream documentation and license."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_env import project_environment, PYTHON

REPO = "google-deepmind/mujoco_menagerie"
REV = "526cc497b73413ecd990200b926be9357c6e6b26"
MANIFEST = ROOT / "robots" / "unitree_go1.manifest.json"
DEST = ROOT / "robots" / "unitree_go1"


def fetch(url, limit):
    for retry in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Group-D-Go1"}), timeout=40) as reply:
                data = reply.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"Unexpected file size for {url}")
            return data
        except OSError:
            if retry == 2:
                raise
            time.sleep(retry + 1)


def digest(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def install():
    env = project_environment(installing=False)
    if Path(sys.prefix).resolve() != PYTHON.parents[1].resolve():
        os.execve(str(PYTHON), [str(PYTHON), "-B", str(Path(__file__).resolve())], env)
    os.environ.update(env)
    if not DEST.resolve().is_relative_to(ROOT) or not MANIFEST.resolve().is_relative_to(ROOT):
        raise ValueError(f"Check model paths {DEST}, {MANIFEST}")
    DEST.mkdir(exist_ok=True)
    if (DEST.stat().st_dev != ROOT.stat().st_dev or not os.access(DEST, os.W_OK)
            or shutil.disk_usage(DEST).free < 150 * 1024**2):
        raise OSError(f"Invalid destination or insufficient disk space: {DEST}")
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    else:
        tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1", 16*1024**2))
        if tree["truncated"]:
            raise ValueError("Incomplete upstream tree")
        entries = {entry["path"].removeprefix("unitree_go1/"): entry["sha"] for entry in tree["tree"]
                   if entry["path"].startswith("unitree_go1/") and entry["type"] == "blob"}
        manifest = dict(repository=REPO, commit=REV, git_blobs=entries)
    entries = manifest["git_blobs"]
    if (manifest["commit"] != REV or manifest["repository"] != REPO or
            not {"go1.xml", "LICENSE", "scene.xml"} <= entries.keys()):
        raise ValueError("Invalid upstream model manifest")

    def get(name):
        target = DEST / name
        if (not target.resolve().is_relative_to(DEST.resolve()) or ".." in Path(name).parts
                or Path(name).is_absolute()):
            raise ValueError(f"Check target {target}")
        if target.exists():
            if digest(target.read_bytes()) != entries[name]:
                raise ValueError(f"Existing local file has changes: {target}")
            return
        data = fetch(f"https://raw.githubusercontent.com/{REPO}/{REV}/unitree_go1/{name}", 80*1024**2)
        if digest(data) != entries[name]:
            raise ValueError(f"Git hash mismatch: {target}")
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, entries))
    if not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(entries)} Git blobs at {DEST}")


if __name__ == "__main__":
    install()
