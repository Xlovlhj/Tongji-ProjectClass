"""Offline checks for the recorded Qwen response and the selection gate."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run_pick_place import ROOT, use_project_environment

if __name__ == "__main__":
    use_project_environment()

import numpy as np
import qwen_select as qwen
import replay_qwen_3770 as replay


ORDER = "把滴眼液瓶送到2号床"
DUMMY = "offline-test-only"
LABELS = ["syrup", "other", "tablets", "other", "drops"]
REPLY = dict(items=LABELS, slot=5, medicine="drops", bed=2)


class RequestTraceTests(unittest.TestCase):
    @patch("qwen_select.http.client.HTTPSConnection")
    def test_trace_preserves_original_payload_and_content(self, https):
        conn = https.return_value
        res = conn.getresponse.return_value
        res.status = 200
        raw = json.dumps(REPLY, indent=2) + "\n"
        usage = dict(prompt_tokens=1400, completion_tokens=56, total_tokens=1456)
        res.read.return_value = json.dumps({
            "id": "test-id", "usage": usage, "headers": {"Authorization": DUMMY},
            "choices": [{"finish_reason": "stop", "message": {"content": raw}}],
        }).encode()
        expected = {
            "model": "qwen3-vl-plus", "temperature": 0, "enable_thinking": False,
            "max_tokens": 160, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YWJj"}},
                {"type": "text", "text": qwen.PROMPT + ORDER},
            ]}],
        }
        trace = {}
        for kwargs in ({}, {"trace": trace}):
            self.assertEqual(qwen.request_once(b"abc", ORDER, DUMMY, **kwargs), (REPLY, 1456))
            self.assertEqual(conn.request.call_args.args[:3],
                             ("POST", "/compatible-mode/v1/chat/completions", json.dumps(expected).encode()))
        self.assertEqual(trace["raw_reply"], raw)
        self.assertEqual(trace["request_id"], "test-id")
        self.assertEqual(trace["finish_reason"], "stop")
        self.assertEqual(trace["http_status"], 200)
        self.assertEqual(trace["usage"], usage)
        self.assertNotIn(DUMMY, json.dumps(trace))
        self.assertNotIn("headers", trace)
        qwen.request_once(b"abc", ORDER, DUMMY, prompt="指定提示词")
        expected["messages"][0]["content"][1]["text"] = "指定提示词" + ORDER
        self.assertEqual(json.loads(conn.request.call_args.args[2]), expected)

    @patch("qwen_select.http.client.HTTPSConnection")
    def test_http_error_does_not_record_body_or_headers(self, https):
        conn = https.return_value
        res = conn.getresponse.return_value
        res.status, res.headers = 403, {"Authorization": DUMMY}
        res.read.return_value = b'{"error":"private error text"}'
        trace = {}
        with self.assertRaisesRegex(qwen.Refusal, "^QWEN_HTTP_403$"):
            qwen.request_once(b"abc", ORDER, DUMMY, trace=trace)
        self.assertEqual(trace["http_status"], 403)
        self.assertNotIn("private error text", json.dumps(trace))
        self.assertNotIn(DUMMY, json.dumps(trace))
        conn.close.assert_called_once()


class ReplayStorageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=ROOT / ".tmp")
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.log = StringIO()
        self.request = self.enterContext(patch("qwen_select.request_once", return_value=(REPLY, 1456)))

    def batch(self, repeats=2):
        with redirect_stdout(self.log):
            replay.run_trials(self.out, ["original"] * repeats, b"abc", list(range(5)), DUMMY)

    def test_file_and_directory_synced_before_each_next_request(self):
        operations = []
        sync = os.fsync

        def sync_and_record(fd):
            kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
            operations.append((self.request.call_count, kind))
            sync(fd)

        with patch("replay_qwen_3770.os.fsync", side_effect=sync_and_record):
            self.batch()
        self.assertEqual(operations, [(1, "file"), (1, "directory"), (2, "file"), (2, "directory")])
        self.assertEqual(self.log.getvalue().splitlines()[0], "1 original ACCEPTED [] 1456")
        self.assertEqual(json.loads((self.out / "trial_002.json").read_text())["reply"], REPLY)

    def test_unwritable_directory_prevents_first_request(self):
        with patch.object(Path, "open", side_effect=PermissionError()), \
                self.assertRaisesRegex(SystemExit, "trial_001.json"):
            self.batch()
        self.request.assert_not_called()

    def test_safe_summary_precedes_failed_write_and_batch_stops(self):
        self.request.return_value = (dict(REPLY, slot=0), 1456)
        with patch.object(replay, "write_record", side_effect=PermissionError()), \
                self.assertRaisesRegex(SystemExit, "trial_001.json"):
            self.batch()
        self.request.assert_called_once()
        self.assertEqual(self.log.getvalue().splitlines(), [
            "1 original QWEN_UNCERTAIN ['slot_out_of_range'] 1456",
            f"  items={LABELS} slot=0",
        ])

    def test_no_model_text_or_extra_fields_printed_on_invalid_reply(self):
        self.request.return_value = (dict(REPLY, extra=DUMMY), 1456)
        self.batch(1)
        self.assertEqual(self.log.getvalue().strip(), "1 original QWEN_FORMAT ['QWEN_FORMAT'] 1456")


class SelectionTraceTests(unittest.TestCase):
    def test_gate_matches_original_for_five_candidates(self):
        # Compare against the pre-diagnostic gate for every legal five-label list.
        rows = list(range(1, 6))
        for items in product(("tablets", "syrup", "drops", "other", "unknown"), repeat=5):
            for slot in range(-1, 7):
                reply = dict(REPLY, items=list(items), slot=slot)
                valid = slot in rows and items.count("drops") == 1 and items[slot-1] == "drops"
                try:
                    selected = qwen.validate(reply, rows, "blue", "BED_02")
                except qwen.Refusal as error:
                    self.assertEqual(str(error), "QWEN_UNCERTAIN", reply)
                    self.assertFalse(valid, reply)
                else:
                    self.assertTrue(valid, reply)
                    self.assertEqual(selected, slot, reply)

    def run_choice(self, reply):
        args = SimpleNamespace(instruction=ORDER, target="blue", bed="BED_02", seed=3770,
                               colors=["white"] * 3, distractors=2)
        selector = qwen.Selector(args, DUMMY)
        selector.dual, selector.info = True, {}
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rows = [dict(slot=i, center_xy_m=[i / 10, .4]) for i in range(1, 6)]
        with TemporaryDirectory(dir=ROOT / ".tmp") as folder, \
                patch("dual_vision.numbered_input", return_value=(rgb, rows)), \
                patch("qwen_select.request_once", return_value=(reply, 1456)) as request:
            selector.output = Path(folder)
            picked = selector.choose(rgb, None, {"camera": "wrist_camera"})
            record = (selector.output / "qwen_decision.json").read_text(encoding="utf-8")
        request.assert_called_once()
        self.assertNotIn(DUMMY, record)
        self.assertIsNone(selector._token)
        return picked, json.loads(record)

    def test_uncertain_records_all_causes_without_accepting(self):
        missing = LABELS[:-1] + ["unknown"]
        duplicate = ["drops"] + LABELS[1:]
        for slot, labels, causes in [
            (0, LABELS, ["slot_out_of_range"]),
            (6, LABELS, ["slot_out_of_range"]),
            (3, LABELS, ["slot_label_mismatch"]),
            (5, duplicate, ["target_multiple"]),
            (0, missing, ["slot_out_of_range", "target_missing"]),
            (5, missing, ["target_missing", "slot_label_mismatch"]),
        ]:
            with self.subTest(slot=slot, items=labels):
                reply = dict(REPLY, slot=slot, items=labels)
                self.assertCountEqual(qwen.selection_issues(reply), causes)
                picked, record = self.run_choice(dict(reply, items=[[v] for v in labels]))
                self.assertIsNone(picked)
                self.assertEqual(record["status"], "QWEN_UNCERTAIN")
                self.assertEqual(record["rejected_reply"], reply)
                self.assertCountEqual(record["issues"], causes)
                self.assertNotIn("decision", record)

    def test_valid_choice_is_still_accepted(self):
        self.assertEqual(qwen.selection_issues(REPLY), [])
        picked, record = self.run_choice(REPLY)
        self.assertEqual(picked["slot"], 5)
        self.assertEqual(record["status"], "ACCEPTED")
        self.assertEqual(record["decision"], REPLY)
        self.assertNotIn("rejected_reply", record)

    def test_unexpected_fields_and_wrong_bed_are_rejected_first(self):
        for change, status in [({"extra": DUMMY}, "QWEN_FORMAT"), ({"bed": 1}, "QWEN_ORDER_MISMATCH")]:
            with self.subTest(status=status):
                picked, record = self.run_choice(dict(REPLY, slot=0, **change))
                self.assertIsNone(picked)
                self.assertEqual(record["status"], status)
                self.assertNotIn("decision", record)
                self.assertNotIn("rejected_reply", record)


if __name__ == "__main__":
    unittest.main()
