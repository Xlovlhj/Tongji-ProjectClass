"""Offline credential checks for the Qwen launcher using a temporary home."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import run_qwen
from run_pick_place import ROOT


class LauncherKeyTests(unittest.TestCase):
    def setUp(self):
        tmp = ROOT / ".tmp"
        tmp.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        home = Path(folder.name)
        self.key_file = home / ".config" / "ward-qwen" / "api-key"
        self.key_file.parent.mkdir(parents=True)
        self.xdg = home / "project-cache" / "config"
        environment = patch.object(os, "environ", {"HOME": str(home), "XDG_CONFIG_HOME": str(self.xdg)})
        environment.start()
        self.addCleanup(environment.stop)
        self.assertEqual(Path.home(), home)

    def test_home_file_even_when_project_changes_xdg(self):
        other = self.xdg / "ward-qwen" / "api-key"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"wrong-location")
        self.key_file.write_bytes(b"file-only-test\r\n")
        for env in (None, "", " \t "):
            with self.subTest(env=env):
                if env is not None:
                    os.environ["DASHSCOPE_API_KEY"] = env
                key, source = run_qwen.load_api_key()
                self.assertEqual(key, "file-only-test")
                self.assertIn("ward-qwen/api-key", str(source))

    def test_environment_overrides_file(self):
        self.key_file.write_bytes(b"file-only-test")
        os.environ["DASHSCOPE_API_KEY"] = "env-only-test"
        key, source = run_qwen.load_api_key()
        self.assertEqual(key, "env-only-test")
        self.assertIn("DASHSCOPE_API_KEY", source)

    def test_explicit_stdin_overrides_environment_and_file(self):
        self.key_file.write_bytes(b"file-only-test")
        os.environ["DASHSCOPE_API_KEY"] = "env-only-test"
        with patch.object(sys, "stdin", io.StringIO("pipe-only-test\nsecond-line\n")):
            key, _ = run_qwen.load_api_key(key_stdin=True)
            self.assertEqual(key, "pipe-only-test")
            self.assertEqual(sys.stdin.readline(), "second-line\n")

    def test_explicit_stdin_rejects_terminal_or_empty_input(self):
        self.key_file.write_bytes(b"file-only-test")
        terminal = Mock()
        terminal.isatty.return_value = True
        for stream in (terminal, io.StringIO("")):
            with patch.object(sys, "stdin", stream), self.assertRaises(ValueError):
                run_qwen.load_api_key(key_stdin=True)
        terminal.readline.assert_not_called()

    def test_missing_or_unreadable_file_does_not_prompt(self):
        terminal = Mock()
        terminal.isatty.return_value = True
        with patch.object(sys, "stdin", terminal), patch("getpass.getpass") as prompt:
            with self.assertRaises(ValueError):
                run_qwen.load_api_key()
            self.key_file.mkdir()
            with self.assertRaises(ValueError):
                run_qwen.load_api_key()
            prompt.assert_not_called()
            terminal.readline.assert_not_called()

    def test_reject_malformed_files_without_disclosing_contents(self):
        for data in (b"", b" \n", b"private-test\xff", b"private-test\nmore",
                     b"private-test\x00more", "private-test密".encode()):
            with self.subTest(data=data):
                self.key_file.write_bytes(data)
                with self.assertRaises(ValueError) as error:
                    run_qwen.load_api_key()
                self.assertNotIn("private-test", str(error.exception))

    def test_check_key_only_reports_source_and_skips_simulation(self):
        delivery, handoff = Mock(), Mock()
        output = io.StringIO()
        modules = {"run_delivery": delivery, "run_handoff": handoff}

        def prepare_environment():
            self.key_file.write_bytes(b"private-test\n")

        with patch.object(sys, "argv", ["run_qwen.py", "--check-key"]), \
                patch.object(run_qwen, "use_project_environment", side_effect=prepare_environment), \
                patch.object(run_qwen, "Selector") as selector, patch.dict(sys.modules, modules), \
                redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(run_qwen.main(), 0)
        selector.assert_not_called()
        delivery.record_delivery.assert_not_called()
        handoff.record_handoff.assert_not_called()
        self.assertIn("ward-qwen/api-key", output.getvalue())
        self.assertNotIn("private-test", output.getvalue())


if __name__ == "__main__":
    unittest.main()
