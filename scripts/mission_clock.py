"""Wall-clock pacing for the demo. Never changes integration dt or control gains."""
from contextlib import contextmanager
import math
import os
import select
import time

MIN_RATE, MAX_RATE = .10, 4.00


def checked_rate(value):
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError('Invalid rate')
    rate = float(value)
    if not math.isfinite(rate) or not MIN_RATE <= rate <= MAX_RATE:
        raise ValueError('Speed must be 0.10 to 4.00')
    return round(rate, 2)


class RateInput:
    """A private pipe from the web launcher, not a command interpreter."""
    def __init__(self, fd):
        self.fd = fd
        self.tail = b''

    def __call__(self):
        if self.fd is None or not select.select([self.fd], [], [], 0)[0]:
            return None
        block = os.read(self.fd, 4096)
        if not block:
            self.fd = None
            return None
        *values, self.tail = (self.tail + block).split(b'\n')
        for raw in reversed(values):
            try:
                return checked_rate(raw.decode('ascii'))
            except ValueError:
                continue
        return None


class MissionClock:
    """Absolute monotonic deadlines, with separate inference waits and no debt after a long stall."""
    def __init__(self, sim, rate=1., read=None, now=time.monotonic, sleep=time.sleep):
        self.start_sim = self.previous_sim = float(sim)
        self.now, self.sleep, self.read = now, sleep, read
        self.start = self.deadline = self.now()
        self.rate = checked_rate(rate) if rate is not None else None
        self.changes = []
        self.holds = []
        self.expected = self.excess = 0.
        self.next_check = self.start_sim
        self._note(sim)

    def _note(self, sim):
        self.changes.append(dict(sim_s=round(float(sim), 5), wall_s=round(self.now()-self.start, 5),
                                 rate=self.rate))

    def _read(self, sim):
        value = self.read() if self.read else None
        if value is not None and value != self.rate:
            self.rate = checked_rate(value)
            self._note(sim)

    @contextmanager
    def hold(self, why):
        before = self.now()
        try:
            yield
        finally:
            elapsed = self.now() - before
            self.deadline += elapsed
            self.holds.append(dict(reason=why, sim_s=round(self.previous_sim, 5), wall_s=elapsed))

    def sync(self, sim, force=False):
        if self.rate is None or (not force and sim+1.e-9 < self.next_check):
            return
        sim = float(sim)
        self._read(self.previous_sim)
        step = max(0., sim - self.previous_sim) / self.rate
        self.deadline += step
        self.expected += step
        self.previous_sim = sim
        # Bound both command latency at slow rates and catch-up after rendering stalls.
        self.next_check = sim + min(.02, .032*self.rate)
        remaining = self.deadline-self.now()
        if remaining > 0:
            self.sleep(remaining)
        elif remaining < -.12:
            self.deadline -= remaining
            self.excess -= remaining

    def stats(self, sim):
        elapsed = self.now()-self.start
        active = elapsed-sum(h['wall_s'] for h in self.holds)
        delta = float(sim)-self.start_sim
        return dict(start_sim_s=round(self.start_sim, 5), elapsed_sim_s=round(delta, 5),
                    elapsed_wall_s=round(elapsed, 5), active_wall_s=round(active, 5),
                    scheduled_wall_s=round(self.expected, 5), overrun_s=round(self.excess, 5),
                    effective_rate=round(delta/active, 5) if active>0 else None,
                    changes=self.changes, holds=self.holds)
