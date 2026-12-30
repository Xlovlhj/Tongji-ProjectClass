"""Single-owner MuJoCo worker for the local console. HTTP threads only exchange messages."""
from concurrent.futures import Future, TimeoutError
from contextlib import ExitStack
from queue import Empty, Queue
from threading import Event, Lock, Thread
import time
import traceback

from mission_clock import checked_rate


class FleetService:
    def __init__(self, gait="pretrained"):
        self.gait = gait
        self.commands = Queue()
        self.lock = Lock()
        self.stop = Event()
        self.thread = None
        self.packet = dict(status="starting", error=None, rate=1.)
        self.last_view = 0.
        self.rate = 1.

    def snapshot(self):
        with self.lock:
            self.last_view = time.monotonic()
            if self.thread is None:
                self.thread = Thread(target=self.run, name="fleet-physics", daemon=True)
                self.thread.start()
            return self.packet

    def request(self, path, body):
        if path == "/fleet/order":
            if any(not isinstance(body.get(k), str) for k in ("dog","target","bed")):
                raise ValueError("请填写机器狗、药品和床位")
        elif path == "/fleet/speed":
            try:
                body = dict(rate=checked_rate(body.get("rate")))
            except (TypeError, ValueError, OverflowError):
                raise ValueError("倍速范围为 0.10 到 4.00。") from None
        elif path != "/fleet/reset":
            raise ValueError("未知调度请求")
        if self.snapshot()["status"] == "starting":
            raise ValueError("双狗场景正在加载")
        ticket = Future()
        self.commands.put((path, body, ticket))
        try:
            return ticket.result(timeout=8)
        except TimeoutError:
            ticket.cancel()
            raise ValueError("仿真忙，请检查订单状态") from None

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)

    def publish(self, world, render=False):
        packet = world.snapshot(render)
        with self.lock:
            self.packet = dict(packet, rate=self.rate)

    def command(self, world, request):
        path, body, ticket = request
        if not ticket.set_running_or_notify_cancel():
            return False
        try:
            if path == "/fleet/reset":
                if world and world.busy and not world.error:
                    raise ValueError("请等运行中的机器狗返回后再重置")
                with self.lock:
                    self.packet = dict(status="starting", error=None, rate=self.rate)
                ticket.set_result(dict(accepted=True))
                return True
            if not world or world.error:
                raise ValueError("当前场景已停止，请重置场景")
            if path == "/fleet/order":
                world.order(body["dog"], body["target"], body["bed"])
            else:
                self.rate = body["rate"]
            self.publish(world)
            ticket.set_result(dict(accepted=True, rate=self.rate))
        except ValueError as exc:
            ticket.set_exception(exc)
        except Exception:
            ticket.set_exception(ValueError("请求失败，请查看仿真记录"))
            raise
        return False

    def update(self, world):
        if self.stop.is_set():
            raise InterruptedError
        # The idle loop handles reset, including a request arriving on the final tick.
        while world.busy and not self.commands.empty():
            self.command(world, self.commands.get_nowait())
        now = time.monotonic()
        if now >= self.next_frame and now - self.last_view < 3:
            self.publish(world, True)
            self.next_frame = now + .14
        self.deadline = max(now - .15, self.deadline + 10*world.dt/self.rate)
        self.stop.wait(max(0, self.deadline - time.monotonic()))

    def run(self):
        while not self.stop.is_set():
            world = None
            with ExitStack() as stack:
                try:
                    from fleet_world import World
                    world = World(stack, gait=self.gait, update=self.update)
                    self.publish(world, True)
                except Exception as exc:
                    traceback.print_exc()
                    with self.lock:
                        self.packet = dict(status="error", error=f"场景初始化失败 · {exc}", rate=self.rate)
                    world = None
                while not self.stop.is_set():
                    try:
                        item = self.commands.get(timeout=.25)
                    except Empty:
                        continue
                    try:
                        if self.command(world, item):
                            break
                        if world and world.busy and not world.error:
                            self.next_frame = self.deadline = time.monotonic()
                            while world.busy:
                                world.step()
                            self.publish(world, True)
                    except InterruptedError:
                        if world:
                            world.fail("控制台关闭，任务中止")
                        return
                    except Exception as exc:
                        traceback.print_exc()
                        try:
                            world.fail(str(exc) or type(exc).__name__)
                            self.publish(world, True)
                        except Exception:
                            traceback.print_exc()
                            with self.lock:
                                self.packet = dict(status="error", error="仿真停止，请重置场景", rate=self.rate)
                            world = None
