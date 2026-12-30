"""Offline console tests with a local worker in place of MuJoCo and Qwen."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_pick_place
import run_qwen
import ward_console as web


ORDER = "把糖浆瓶送到2号床"
WORKER = r'''
import json, sys
from pathlib import Path

args = sys.argv
assert "--web" in args and "--video" in args
job = args[args.index("--console-run-id") + 1]
folder = Path("output") / "dual_camera" / job
order = args[args.index("--instruction") + 1]
print(job)
print("  " + "长" * 500 + "  ")
print()
for i in range(130):
    print(i)
print("Authorization: Bearer test-credential", file=sys.stderr)
print("stderr 原文", file=sys.stderr, end="")
record = dict(run_id=job, qwen=dict(instruction=order), checks=[], frames=[dict(t=0)])
(folder / "result.json").write_text(json.dumps(record))
(folder / "dual.mp4").write_bytes(b"test")
(folder / "demo.html").write_text(job)
'''


class LocalRequest(web.Console):
    """Exercise the handlers without a listening socket."""
    def __init__(self, path):
        self.path = path
        self.server = SimpleNamespace(server_port=8765)
        body = json.dumps({"instruction": ORDER}).encode()
        self.rfile = io.BytesIO(body)
        self.headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765",
                        "Content-Type": "application/json", "Content-Length": str(len(body))}

    def send(self, data, mime=None, code=200):
        return code, data


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=web.ROOT / ".tmp")))
        self.enterContext(patch.object(run_pick_place, "ROOT", root))
        self.enterContext(patch.multiple(web, HERE=root, ROOT=root, RUNS=root / "output" / "dual_camera",
                                         state=dict(web.state, lines=[])))
        self.worker = root / "run_qwen.py"
        self.worker.write_text(WORKER, encoding="utf8")

    def launch(self):
        # Hold the worker until the busy check is complete, then run it synchronously.
        with patch.object(web.threading, "Thread") as thread:
            code, reply = LocalRequest("/start").do_POST()
            self.assertEqual(code, 202)
            self.assertEqual(LocalRequest("/start").do_POST()[0], 409)
            thread.return_value.start.assert_called_once()
            starting = web.snapshot()
            self.assertEqual(starting["lines"], [])
            self.assertIsNone(starting["record"])
            self.assertFalse(starting["replay"])
        kwargs = thread.call_args.kwargs
        kwargs["target"](*kwargs["args"])
        return reply["job"]

    def test_repeat_order_runs_twice_and_resets_cursor(self):
        first = self.launch()
        self.assertEqual(web.snapshot()["record"]["run_id"], first)
        second = self.launch()
        self.assertNotEqual(first, second)
        for job in (first, second):
            log = (web.RUNS / job / "terminal.log").read_text(encoding="utf8")
            self.assertTrue(log.startswith(job + "\n"))
        code, packet = LocalRequest(f"/pulse?job={first}&offset=12").do_GET()
        self.assertEqual(code, 200)
        self.assertEqual(packet["offset"], 0)
        self.assertEqual(packet["lines"][0], second + "\n")
        self.assertEqual(packet["record"]["qwen"]["instruction"], ORDER)
        self.assertTrue(packet["video"])
        self.assertTrue(packet["replay"])
        self.assertEqual(LocalRequest("/video/" + first).do_GET()[0], 404)
        self.assertEqual(LocalRequest("/replay/" + first).do_GET()[0], 404)

    def test_full_output_and_reconnect(self):
        job = self.launch()
        expected = [job + "\n", "  " + "长"*500 + "  \n", "\n"]
        expected.extend(f"{i}\n" for i in range(130))
        expected.extend(["[敏感输出已隐藏]\n", "stderr 原文"])
        self.assertEqual((web.RUNS / job / "terminal.log").read_text(encoding="utf8"), "".join(expected))
        _, packet = LocalRequest("/terminal/output").do_GET()
        self.assertEqual(packet["lines"], expected)
        self.assertIsNone(packet["record"])
        revision = web.snapshot()["revision"]
        _, delta = LocalRequest(f"/pulse?job={job}&offset=130&since={revision}").do_GET()
        self.assertTrue(delta["unchanged"])
        self.assertEqual(delta["lines"], expected[130:])
        self.assertEqual(web.snapshot(job=job, offset=len(expected))["lines"], [])
        self.assertEqual(web.snapshot(job=job, offset=999)["lines"], expected)
        self.assertEqual(LocalRequest("/terminal/output?offset=-1").do_GET()[0], 400)

    def test_failed_launch_does_not_reuse_previous_record(self):
        first = self.launch()
        self.worker.write_text('import sys\nprint("启动失败", file=sys.stderr)\nsys.exit(7)\n', encoding="utf8")
        failed = self.launch()
        self.assertNotEqual(failed, first)
        packet = web.snapshot()
        self.assertFalse(packet["busy"])
        self.assertEqual(packet["exit_code"], 7)
        self.assertEqual(packet["lines"], ["启动失败\n"])
        self.assertTrue(packet["error"])
        self.assertIsNone(packet["record"])
        self.assertFalse(packet["video"])
        self.assertFalse(packet["replay"])
        # A stray last live frame cannot serve as the completed recording.
        (web.RUNS / failed / "live.json").write_text(json.dumps({"run_id": failed, "live": True}))
        self.assertIsNone(web.snapshot()["record"])

    def test_launcher_rejects_existing_run_or_another_bed_before_reading_credentials(self):
        job = self.launch()
        with patch.object(run_qwen, "ROOT", web.ROOT), patch.object(run_qwen, "use_project_environment"), \
                patch.object(run_qwen, "load_api_key") as key:
            for run_id in (job, job.replace("BED_02", "BED_01"), "../" + job):
                argv = ["run_qwen.py", "--web", "--speed-stdin", "--instruction", ORDER,
                        "--console-run-id", run_id]
                with self.subTest(run=run_id), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stdin", io.StringIO()), redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as exc:
                    run_qwen.main()
                self.assertEqual(exc.exception.code, 2)
            key.assert_not_called()


if __name__ == "__main__":
    unittest.main()
