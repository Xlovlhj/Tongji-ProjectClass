"""仅用于教学仿真。用千问识别指定道具，再用现有 UR5e 和 Go1 执行。"""
import argparse
import os
from pathlib import Path
import re
import sys

from run_pick_place import ROOT, use_project_environment
from qwen_select import MODEL, MODELS, NAMES, PAINT, Selector, parse_order

DEFAULT_GAIT = "pretrained"


def add_gait_argument(parser):
    parser.add_argument("--gait", choices=("pretrained", "analytic"), default=DEFAULT_GAIT,
                        help="Go1 导航步态，pretrained 使用预训练策略，analytic 使用解析步态，默认 %(default)s")


def load_api_key(*, key_stdin=False):
    """Read the existing local credential without depending on shell startup."""
    path = Path.home() / ".config" / "ward-qwen" / "api-key"
    if key_stdin:
        if sys.stdin.isatty():
            raise ValueError("--key-stdin 仅用于非交互标准输入；直接运行即可读取本地密钥文件")
        key, source = sys.stdin.readline().strip(), "标准输入"
    else:
        key, source = os.environ.pop("DASHSCOPE_API_KEY", "").strip(), "环境变量 DASHSCOPE_API_KEY"
        if not key:
            # project_environment redirects XDG_CONFIG_HOME to the external drive.
            # The user's existing credential remains in their home configuration.
            source = f"本地文件 {path}"
            try:
                key = path.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                raise ValueError(f"未找到本地密钥文件 {path}，且 DASHSCOPE_API_KEY 未设置") from None
            except (OSError, UnicodeError):
                raise ValueError(f"无法读取本地密钥文件 {path}，请检查文件权限和 UTF-8 编码") from None
    if not key:
        raise ValueError(f"{source} 中的 API Key 为空")
    if not key.isascii() or not key.isprintable():
        raise ValueError(f"{source} 中的 API Key 格式异常，应为单行 ASCII 文本")
    return key, source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instruction", help="例如：把糖浆瓶送到2号床。仅限虚构任务。")
    p.add_argument("--model", choices=MODELS, default=MODEL, help="千问选药模型，默认 %(default)s")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--distractors", type=int, choices=(0,1,2), default=2, help="额外道具数（默认 2，带盖罐、小纸盒）")
    p.add_argument("--colors", choices=tuple(PAINT), nargs=3, help="片剂、糖浆、滴眼液的封签颜色，默认按种子选择")
    p.add_argument("--handoff-only", action="store_true", help="只运行装药并验证交接")
    add_gait_argument(p)
    p.add_argument("--view", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--key-stdin", action="store_true", help="通过非交互式标准输入读一行密钥")
    p.add_argument("--check-key", action="store_true", help="只检查密钥能否读取并显示来源，不调用 API")
    p.add_argument("--web",action="store_true",help="导出带双相机和 SLAM 轨迹的离线网页")
    p.add_argument("--score-trace", action="store_true", help="另存单狗仿真真值与步态指令，仅供离线评分")
    from mission_clock import checked_rate
    p.add_argument("--speed",type=checked_rate,help="仿真速度，0.10 至 4.00，网页和可视化默认 1.00")
    p.add_argument("--speed-stdin",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--console-run-id", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.speed_stdin and (args.key_stdin or not args.web or sys.stdin.isatty()):
        p.error("--speed-stdin 仅用于控制台的独立管道")
    if args.speed is None and (args.web or args.view):
        args.speed=1.
    if args.seed < 0:
        p.error("种子应为非负整数")
    if not args.check_key:
        if not args.instruction:
            p.error("运行仿真需要 --instruction")
        try:
            args.target, args.bed = parse_order(args.instruction)
        except ValueError as e:
            p.error(str(e))
    use_project_environment()
    # The console reserves a fresh directory before launching us so it can also
    # retain stderr from startup failures. Never accept an arbitrary path.
    folder = None
    if args.console_run_id is not None:
        if (not args.speed_stdin or args.check_key or
                not re.fullmatch(r"\d{8}T\d{6}_\d{6}Z_" + f"{args.seed}_{args.bed}", args.console_run_id)):
            p.error("无效的控制台运行编号")
        folder = ROOT / "output" / "dual_camera" / args.console_run_id
        if (folder.resolve() != folder or not folder.is_dir() or
                folder.stat().st_dev != ROOT.stat().st_dev or
                any(entry.name != "terminal.log" for entry in folder.iterdir())):
            p.error("控制台运行目录不可用或已有记录")
    try:
        key, source = load_api_key(key_stdin=args.key_stdin)
    except ValueError as e:
        p.error(str(e))
    if args.check_key:
        del key
        print(f"已读取 API Key，来源为{source}。未调用 API。")
        return 0
    args.medicine = NAMES[args.target]
    args.scenario, args.navigation, args.slam_video = "normal", "slam", False
    args.qwen_selector = Selector(args, key)
    del key
    from dual_mission import run
    return 0 if run(args, out=folder)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
