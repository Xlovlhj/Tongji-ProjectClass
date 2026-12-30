"""Qwen vision chooses a numbered simulated bottle. Only calibrated depth sets XYZ."""
import base64
import http.client
import json
import random
import re
import time

MODEL = "qwen3-vl-plus"
MODELS = (MODEL, "qwen3.8-flash")
HOST = "dashscope.aliyuncs.com"
# These names are stable legacy object keys, independent of the actual seal paint.
NAMES = {"red": "tablets", "green": "syrup", "blue": "drops"}
LEXICON = {"red": r"片剂|药片|tablets?", "green": r"糖浆|syrup",
           "blue": r"滴眼液|眼药水|(?:eye[ -]?)?drops?"}
PAINT = {"red": (.85, .04, .06), "blue": (.05, .25, .92), "white": (.96, .96, .96)}
PROMPT = """这是教学机器人腕部相机拍摄的药台照片。每个数字通过指示线对应一个物体，按图片从左到右编号。
请独立识别各个物品。合法类别为 tablets（片剂瓶，A 或 TABLETS）、syrup（糖浆瓶，B 或 SYRUP）、drops（滴眼液，C 或 DROPS）、other（普通盒、无标识的罐等干扰物）、unknown（看不清）。根据瓶形及标签判断，不要按颜色或位置猜。
只返回 JSON 对象，包含 items（一维字符串数组，每个编号一个小写英文类别字符串，按编号顺序，不嵌套）、slot（指令目标的整数编号，从 1 开始；缺失、不唯一或不确定填 0）、medicine（指令要求的类别字符串）、bed（床号整数 1 或 2）。不得跳过干扰物。指令："""


class Refusal(Exception):
    """Safe, short reason codes. Never include headers or response bodies."""


def parse_order(text):
    if (not 1 <= len(text) <= 100 or re.search(r"[\r\n]|sk-|https?://|不要|别送|取消|不要抓|\bnot\b", text, re.I)):
        raise ValueError("请只输入仿真指令，不含个人信息或凭证")
    keys = [k for k, pattern in LEXICON.items() if re.search(pattern, text, re.I)]
    beds = re.findall(r"(?:第\s*)?([一二1-9])\s*(?:号|張|张)?\s*(?:病)?床|(?:bed|床位)\s*[_#-]?\s*0?([1-9])\b", text, re.I)
    if len(keys) != 1 or len(beds) != 1 or re.search(r"\d{2,}\s*号?(病)?床", text):
        raise ValueError("请指定一种道具（片剂瓶、糖浆瓶或滴眼液瓶）和一个床位，例如：把糖浆瓶送到2号床")
    bed = "".join(beds[0]).translate(str.maketrans("一二", "12"))
    if bed not in ("1", "2"):
        raise ValueError("仅支持 1 号和 2 号床")
    return keys[0], "BED_0"+bed


def request_once(jpeg, instruction, key, model=MODEL, *, trace=None, prompt=PROMPT):
    if model not in MODELS:
        raise Refusal("QWEN_UNKNOWN_MODEL")
    if not key or not key.isascii() or not key.isprintable():
        raise Refusal("QWEN_KEY_REQUIRED")
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    payload = {"model": model, "temperature": 0, "enable_thinking": False, "max_tokens": 160,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {"url": url}},
                   {"type": "text", "text": prompt+instruction}]}]}
    # HTTPSConnection does not follow redirects. Do not log exception bodies.
    conn = http.client.HTTPSConnection(HOST, timeout=18)
    try:
        conn.request("POST", "/compatible-mode/v1/chat/completions",
                     json.dumps(payload).encode(), {"Content-Type": "application/json",
                                                    "Authorization": "Bearer "+key})
        res = conn.getresponse()
        if trace is not None:
            trace["http_status"] = res.status
        if res.status != 200:
            raise Refusal(f"QWEN_HTTP_{res.status}")
        data = json.loads(res.read(65536))
        choice = data["choices"][0]
        if trace is not None:
            # Only the diagnostic replay needs model text. Never copy HTTP headers
            # or an error response into the log, even if the API returns one.
            usage = data.get("usage") or {}
            trace.update(request_id=data.get("id"), response_model=data.get("model"),
                         finish_reason=choice.get("finish_reason"),
                         raw_reply=(choice.get("message") or {}).get("content"),
                         usage={k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                if isinstance(usage, dict) and type(usage.get(k)) is int})
        if choice["finish_reason"] != "stop":
            raise Refusal("QWEN_INCOMPLETE")
        reply = json.loads(choice["message"]["content"])
        tokens = data.get("usage", {}).get("total_tokens")
        return reply, tokens if type(tokens) is int else None
    except (OSError, http.client.HTTPException):
        raise Refusal("QWEN_NETWORK") from None
    except (ValueError, TypeError, AttributeError, KeyError, IndexError):
        raise Refusal("QWEN_FORMAT") from None
    finally:
        conn.close()


def normalize_items(reply):
    # A few VL responses wrap each label in a singleton array. Never guess missing slots.
    if type(reply) is dict and type(reply.get("items")) is list:
        items = reply["items"]
        if items and all(type(v) is list and len(v)==1 and type(v[0]) is str for v in items):
            return dict(reply, items=[v[0] for v in items])
    return reply


def selection_issues(reply):
    """Report all failed checks after schema, length and order validation."""
    slot, items, target = reply["slot"], reply["items"], reply["medicine"]
    issues = []
    if not 1 <= slot <= len(items):
        issues.append("slot_out_of_range")
    elif items[slot-1] != target:
        issues.append("slot_label_mismatch")
    count = items.count(target)
    if count != 1:
        issues.append("target_missing" if count == 0 else "target_multiple")
    return issues


def validate(reply, ordered, target, bed):
    if (type(reply) is not dict or set(reply) != {"slot","bed","medicine","items"}
            or type(reply["slot"]) is not int or type(reply["bed"]) is not int
            or reply["medicine"] not in NAMES.values() or type(reply["items"]) is not list
            or len(reply["items"]) != len(ordered)
            or any(v not in (*NAMES.values(), "other", "unknown") for v in reply["items"])):
        raise Refusal("QWEN_FORMAT")
    if reply["medicine"] != NAMES[target] or reply["bed"] != int(bed[-1]):
        raise Refusal("QWEN_ORDER_MISMATCH")
    if selection_issues(reply):
        raise Refusal("QWEN_UNCERTAIN")
    return ordered[reply["slot"]-1]


class Selector:
    def __init__(self, args, key):
        self._token = key
        self.model = getattr(args, "model", MODEL)
        self.instruction, self.target, self.bed = args.instruction, args.target, args.bed
        rng = random.Random(args.seed + 6021)
        self.paint = args.colors or [rng.choice(tuple(PAINT)) for _ in NAMES]
        self.status = "NOT_REQUESTED"
        self.ordered = []
        self.picked = self.confirmed_label = self.removal_ok = None
        self.extra_count = args.distractors

    def prepare(self, model, result, output):
        import numpy as np
        self.output = output
        self.info = result["qwen"] = dict(model=self.model, instruction=self.instruction,
            medicine=NAMES[self.target], bed=self.bed, status=self.status,
            colors=dict(zip(NAMES.values(), self.paint)), distractors=self.extra_count, method="wrist_rgbd_qwen_v2")
        for key, name in zip(NAMES, self.paint):
            rgb = PAINT[name]
            model.geom("label_"+key).rgba[:3] = rgb
            # Match the printed band to the new seal. Keep its letter legible.
            tid = model.texture("wrap_"+key).id
            off = int(model.tex_adr[tid])
            img = model.tex_data[off:off+240*480*3].reshape(240,480,3)
            accent = (np.array(rgb) * (145 if name == "white" else 200)).astype(np.uint8)
            img[:16] = img[-14:] = accent
            block = img[56:172,35:147]
            block[block.max(axis=2) < 218] = accent

    def choose(self, rgb, depth, calibration):
        import cv2
        if getattr(self, "dual", False):
            from dual_vision import numbered_input
        else:
            from wrist_sensing import numbered_input
        from run_handoff import write_json
        self.input_frame = rgb.copy()
        self.info["camera"] = calibration
        try:
            if calibration.get("camera") != "wrist_camera":
                raise Refusal("QWEN_WRIST_CAMERA_REQUIRED")
            try:
                view, self.ordered = numbered_input(rgb, depth, calibration)
            except ValueError:
                raise Refusal("QWEN_WRIST_VIEW_UNCLEAR") from None
            self.input_frame = view
            self.info["candidate_count"] = len(self.ordered)
            if not 1 <= len(self.ordered) <= 8:
                raise Refusal("QWEN_CANDIDATES_UNCLEAR")
            self.info["slots_xy_m"] = [obj["center_xy_m"] for obj in self.ordered]
            bgr = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                raise Refusal("QWEN_IMAGE_FAILED")
            jpeg = buf.tobytes()
            (self.output / "qwen_input.jpg").write_bytes(jpeg)
            start = time.monotonic()
            reply, tokens = request_once(jpeg, self.instruction, self._token, self.model)
            self.info.update(elapsed_s=round(time.monotonic()-start, 3), tokens=tokens)
            reply = normalize_items(reply)
            chosen = validate(reply, self.ordered, self.target, self.bed)
            self.picked = chosen
            self.confirmed_label = {v:k for k,v in NAMES.items()}[reply["medicine"]]
            self.info["decision"] = reply
            self.status = "ACCEPTED"
            print(f"Qwen 选中 {reply['slot']} 号 {reply['medicine']}，订单与编号一致，目的地 {self.bed}", flush=True)
            return chosen
        except Refusal as error:
            self.status = str(error)
            if self.status == "QWEN_UNCERTAIN":
                # Only keep schema-checked fields. Downstream consumers rely on
                # "decision" being absent when the arm must not move.
                self.info.update(rejected_reply=reply, issues=selection_issues(reply))
            print(f"未抓取：{self.status}（不会切换为按颜色选药）", flush=True)
            return None
        finally:
            self._token = None
            self.info["status"] = self.status
            write_json(self.output / "qwen_decision.json", self.info)
