"""Set up and use the D-group Python environment on the project's external drive."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / "bin" / "python"
USAGE = """从项目根目录运行
  python3 project_env.py setup                  创建环境并安装已锁定的依赖
  python3 project_env.py check [--models] [--window]  验证物理、图像、模型或窗口
  python3 project_env.py run <脚本或 Python 参数>     使用盘内 Python 和项目缓存
"""


def project_environment(installing):
    device = ROOT.stat().st_dev
    if device == Path("/").stat().st_dev:
        raise RuntimeError(f"项目位于系统根分区，请先挂载移动盘并从盘内运行：{ROOT}")
    disk = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}").resolve()
    if not any(p.name.startswith("usb") or
               ((p / "removable").is_file() and (p / "removable").read_text().strip() == "1")
               for p in (disk, *disk.parents)):
        raise RuntimeError(f"未识别到项目所在的 USB 或可移动块设备：{ROOT}")
    if installing and not PYTHON.is_file() and shutil.disk_usage(ROOT).free < 600 * 1024**2:
        raise RuntimeError(f"首次安装的环境与下载缓存约需 600 MiB，请检查移动盘空间：{ROOT}")

    cache = ROOT / ".cache"
    tmp = ROOT / ".tmp"
    paths = {
        "XDG_CACHE_HOME": cache,
        "PIP_CACHE_DIR": cache / "pip",
        "MESA_SHADER_CACHE_DIR": cache / "mesa",
        "__GL_SHADER_DISK_CACHE_PATH": cache / "nvidia",
        "XDG_CONFIG_HOME": cache / "config",
        "XDG_STATE_HOME": cache / "state",
        "XDG_DATA_HOME": cache / "data",
        "TMPDIR": tmp,
        "TEMP": tmp,
        "TMP": tmp,
    }
    for path in dict.fromkeys([VENV, ROOT / "experiments", *paths.values()]):
        target = path.resolve()
        if not target.is_relative_to(ROOT):
            raise RuntimeError(f"目录指向项目外：{path}")
        parent = target
        while not parent.exists():
            parent = parent.parent
        if parent.stat().st_dev != device:
            raise RuntimeError(f"目录指向其他卷：{path}")
        target.mkdir(parents=True, exist_ok=True)
        if target.stat().st_dev != device or not os.access(target, os.W_OK):
            raise RuntimeError(f"目录必须位于移动盘且可写：{path}")

    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_LOG"):
        env.pop(key, None)
    env.update({key: str(path) for key, path in paths.items()})
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               VIRTUAL_ENV=str(VENV), PATH=str(VENV / "bin") + os.pathsep + env["PATH"])
    return env


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print(USAGE)
        return 0 if args else 2
    mode, *rest = args
    if mode not in ("setup", "check", "run") or (mode == "setup" and rest) or (mode == "run" and not rest):
        print(USAGE, file=sys.stderr)
        return 2
    env = project_environment(installing=mode == "setup")
    if mode == "setup":
        if not (VENV / "pyvenv.cfg").is_file() or not PYTHON.is_file():
            subprocess.run([sys.executable, "-B", "-m", "venv", "--copies", str(VENV)],
                           env=env, cwd=ROOT, check=True)
        if subprocess.run([PYTHON, "-m", "pip", "--version"], env=env, cwd=ROOT,
                          stdout=subprocess.DEVNULL).returncode:
            subprocess.run([PYTHON, "-m", "ensurepip"], env=env, cwd=ROOT, check=True)
        subprocess.run([PYTHON, "-m", "pip", "install", "--only-binary=:all:",
                        "-r", ROOT / "requirements.txt"], env=env, cwd=ROOT, check=True)
        command = [PYTHON, "-m", "pip", "check"]
    else:
        if not (VENV / "pyvenv.cfg").is_file() or not PYTHON.is_file():
            raise RuntimeError("找不到盘内 Python 环境，请先运行 python3 project_env.py setup")
        if mode == "check":
            env.setdefault("MUJOCO_GL", "egl")
            command = [PYTHON, ROOT / "env_check.py", *rest]
        else:
            command = [PYTHON, *rest]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
