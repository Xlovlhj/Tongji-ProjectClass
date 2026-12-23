"""Offline tests. No API key, GPU or network required."""
import unittest
from unittest.mock import patch
from qwen_select import normalize_items, parse_order, validate, Refusal, request_once


class OrderTests(unittest.TestCase):
    @patch("qwen_select.http.client.HTTPSConnection")
    def test_model_selection(self, https):
        import json
        conn = https.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}'
        for args, expected in [((), "qwen3-vl-plus"), (("qwen3.8-flash",), "qwen3.8-flash")]:
            request_once(b"example", "demo", "test-only", *args)
            self.assertEqual(json.loads(conn.request.call_args.args[2])["model"], expected)
        with self.assertRaisesRegex(Refusal, "UNKNOWN_MODEL"):
            request_once(b"example", "demo", "test-only", "unknown")
        self.assertEqual(conn.request.call_count, 2)

    def test_orders(self):
        self.assertEqual(parse_order("把糖浆送到二号床"), ("green","BED_02"))
        self.assertEqual(parse_order("请把片剂瓶送到第1张病床"), ("red","BED_01"))
        self.assertEqual(parse_order("Take the eye drops to BED_02"), ("blue","BED_02"))

    def test_reject_ambiguous_or_missing(self):
        for txt in ["送到2号床", "糖浆", "请把滴眼液和片剂送到1号床",
                    "糖浆送到3号床", "糖浆送到1号床和2号床", "不要送糖浆到2号床", "糖浆送到12号床"]:
            with self.subTest(txt=txt), self.assertRaises(ValueError):
                parse_order(txt)

    def test_slot_not_color(self):
        rows = [dict(slot=i) for i in range(1,6)]
        order = {"slot":4, "medicine":"syrup", "bed":2,
                 "items":["other","tablets","drops","syrup","other"]}
        self.assertIs(validate(order,rows,"green","BED_02"),rows[3])
        wrapped=order | {"items":[[s] for s in order["items"]]}
        self.assertEqual(normalize_items(wrapped),order)
        for invalid in [{"slot":0},{"slot":2},{"bed":1},{"slot":True},{"slot":1.0},
                        {"medicine":"drops"},{"coords":[1,2,3]}, {"bed":True},
                        {"items":["other"]*5}, {"items":["syrup"]*5},
                        {"items":["syrup"]}, {"items":[[],[],[],[],[]]}]:
            with self.subTest(invalid=invalid), self.assertRaises(Refusal):
                validate(order | invalid, rows, "green","BED_02")

    def test_depth_yields_no_labels_even_for_unknown_shapes(self):
        import numpy as np
        from fixed_sensing import segments
        depth=np.full((480,640), .94, dtype=np.float32)
        for i, height in enumerate([.04,.060,.072,.09,.11]):
            depth[220:252,90+105*i:122+105*i]-=height
        found=segments(depth, (0.,.455,1.24),40.)
        self.assertEqual(len(found),5)
        for item in found:
            self.assertEqual(set(item),{"center_xy_m","center_px","height_m","box_px","area_px"})

    def test_reject_wrong_or_multiple_removals_and_bad_transfer(self):
        from fixed_sensing import removal_matches, in_tray
        before=[dict(slot=i,center_xy_m=[i/10,0],height_m=.07) for i in range(1,6)]
        self.assertTrue(removal_matches(before,3,before[:2]+before[3:]))
        self.assertFalse(removal_matches(before,3,before[1:]))
        self.assertFalse(removal_matches(before,3,before[2:]))
        one=dict(center_xy_m=[0.,0.],height_m=.07)
        self.assertTrue(in_tray([one],"blue",before[2],True)["ok"])
        for obs,ok in [([],True),([one,one],True),([one],False),([dict(one,height_m=.09)],True)]:
            self.assertFalse(in_tray(obs,"blue",before[2],ok)["ok"])

    @patch("qwen_select.http.client.HTTPSConnection")
    def test_failed_response(self, https):
        conn = https.return_value
        for status,payload,reason in [(403,b"untrusted", "HTTP_403"), (302,b"", "HTTP_302"),
                                     (200,b"invalid", "FORMAT"), (200,b"{}", "FORMAT")]:
            conn.getresponse.return_value.status = status
            conn.getresponse.return_value.read.return_value = payload
            with self.assertRaisesRegex(Refusal, reason):
                request_once(b"image","test","not-a-credential")
        self.assertEqual(conn.request.call_count, 4)
        self.assertEqual(conn.close.call_count, 4)

    @patch("qwen_select.http.client.HTTPSConnection")
    def test_timeout_no_retry(self, https):
        https.return_value.request.side_effect = TimeoutError("details")
        with self.assertRaisesRegex(Refusal, "^QWEN_NETWORK$"):
            request_once(b"image","test","not-a-credential")
        self.assertEqual(https.return_value.request.call_count, 1)


if __name__ == "__main__":
    unittest.main()
