"""Interlock for an individual UR-to-carrier handoff, using simulation seconds."""

from copy import deepcopy
from math import dist, isfinite


class HandoffGate:
    """A new instance owns one round. Only a transition to RELEASED emits a command."""

    dock_hold_s = 0.40
    dock_timeout_s = 5.0
    loading_timeout_s = 30.0
    verify_timeout_s = 3.0
    max_frame_age_s = 0.20
    max_frame_gap_s = 0.22
    max_state_gap_s = 0.25
    confirmation_s = 0.25
    min_frames = 3
    center_drift_m = 0.005
    epsilon = 1e-9

    def __init__(self, round_id, target, bed):
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError("交接需要非空回合编号")
        if target not in ("red", "green", "blue") or bed not in ("BED_01", "BED_02"):
            raise ValueError("交接的药盒或床位编号无效")
        self.round_id, self.target, self.bed = round_id, target, bed
        self.state = "WAIT_DOCK"
        self.failure_reason = None
        self.last_rejection = None
        self.events = []
        self.commands = []
        self.state_since = None
        self.last_time = None
        self.dock_since = None
        self.clear_since = None
        self.last_frame = None
        self.first_confirmed_frame = None
        self.confirmed_frames = 0
        self.first_center = None

    def _transition(self, now, state):
        self.state = state
        self.state_since = now
        self.events.append({"sim_s": now, "state": state})

    def _reject(self, now, reason):
        if reason != self.last_rejection:
            self.events.append({"sim_s": now, "state": self.state, "rejection": reason})
        self.last_rejection = reason
        self.first_confirmed_frame = None
        self.confirmed_frames = 0
        self.first_center = None

    def _fail(self, now, reason):
        self.failure_reason = reason
        self._transition(now, "FAILED")
        self.events[-1].update(reason=reason, last_rejection=self.last_rejection)

    def _observe(self, now, observation):
        if not isinstance(observation, dict):
            self._reject(now, "INVALID_OBSERVATION")
            return
        if observation.get("round_id") != self.round_id:
            self._reject(now, "FRAME_ROUND_MISMATCH")
            return
        stamp = observation.get("stamp_s")
        if not isinstance(stamp, (float, int)) or not isfinite(stamp):
            self._reject(now, "INVALID_FRAME_TIME")
            return
        if (stamp < self.clear_since - self.epsilon or stamp > now + self.epsilon
                or now - stamp > self.max_frame_age_s + self.epsilon):
            self._reject(now, "STALE_OR_OUT_OF_WINDOW_FRAME")
            return
        if self.last_frame is not None and stamp <= self.last_frame + self.epsilon:
            self._reject(now, "REPEATED_OR_REORDERED_FRAME")
            return
        if self.last_frame is not None and stamp - self.last_frame > self.max_frame_gap_s + self.epsilon:
            self._reject(now, "FRAME_GAP")
        self.last_frame = float(stamp)
        if observation.get("ok") is not True:
            self._reject(now, observation.get("reason") or "BASKET_UNCONFIRMED")
            return
        if observation.get("label") != self.target:
            self._reject(now, "WRONG_TARGET")
            return
        center = observation.get("center_basket_xy_m")
        if (not isinstance(center, (list, tuple)) or len(center) != 2
                or not all(isinstance(c, (int, float)) and isfinite(c) for c in center)):
            self._reject(now, "MISSING_VISUAL_CENTER")
            return
        if self.first_center is not None and dist(center, self.first_center) > self.center_drift_m:
            self._reject(now, "BOX_MOVING")
        if self.first_confirmed_frame is None:
            self.first_confirmed_frame = self.last_frame
            self.first_center = tuple(center)
        self.confirmed_frames += 1
        if (self.confirmed_frames < self.min_frames or
                stamp - self.first_confirmed_frame + self.epsilon < self.confirmation_s):
            return
        self.last_rejection = None
        command = {"command": "navigate", "command_id": f"{self.round_id}:depart",
                   "round_id": self.round_id, "target": self.target, "bed": self.bed,
                   "issued_sim_s": now}
        self._transition(now, "RELEASED")
        self.commands.append(command)
        return dict(command)

    def update(self, now, *, dock_ok, arm_clear=False, arm_status="idle", observation=None,
               arm_error=None):
        """Call on each physics tick. Pass observation only when a new camera frame arrives."""
        if self.state in ("FAILED", "RELEASED"):
            return
        now = float(now)
        if not isfinite(now) or now < 0 or (self.last_time is not None and now < self.last_time):
            self._fail(self.last_time if self.last_time is not None else 0.0, "INVALID_CLOCK")
            return
        if self.state_since is None:
            self._transition(now, "WAIT_DOCK")
        gap = 0.0 if self.last_time is None else now - self.last_time
        self.last_time = now
        elapsed = now - self.state_since
        if arm_status not in ("idle", "running", "done", "failed"):
            self._fail(now, "INVALID_ARM_STATUS")
            return
        if arm_status == "failed":
            self._fail(now, arm_error or "ARM_FAILED")
            return
        if self.state == "WAIT_DOCK":
            if arm_status != "idle":
                self._fail(now, "ARM_STARTED_BEFORE_DOCK")
            elif elapsed > self.dock_timeout_s:
                self._fail(now, "DOCK_TIMEOUT")
            elif not dock_ok:
                self.dock_since = None
                self._reject(now, "CARRIER_NOT_DOCKED")
            else:
                if gap > self.max_state_gap_s + self.epsilon:
                    self.dock_since = None
                    self._reject(now, "DOCK_SAMPLE_GAP")
                if self.dock_since is None:
                    self.dock_since = now
                if now - self.dock_since + self.epsilon >= self.dock_hold_s:
                    self.last_rejection = None
                    self._transition(now, "LOADING")
            return

        if not dock_ok:
            self._fail(now, "CARRIER_LOST_DOCK")
            return
        timeout = self.loading_timeout_s if self.state == "LOADING" else self.verify_timeout_s
        if elapsed > timeout:
            if self.state == "VERIFY" and self.confirmed_frames and self.last_frame is not None:
                # Preserve the count and timestamps belonging to the unfinished observation window.
                self.last_rejection = ("FRAME_GAP" if now - self.last_frame > self.max_frame_gap_s + self.epsilon
                                       else "CONFIRMATION_INCOMPLETE")
            self._fail(now, "LOAD_TIMEOUT" if self.state == "LOADING" else "VERIFY_TIMEOUT")
            return
        if gap > self.max_state_gap_s + self.epsilon:
            self._fail(now, "STATE_SAMPLE_GAP")
            return
        if self.state == "LOADING":
            if arm_status != "done":
                return
            self._transition(now, "VERIFY")
        elif arm_status != "done":
            reason = "ARM_RESTARTED_DURING_VERIFICATION" if arm_status == "running" else "ARM_COMPLETION_LOST"
            self._fail(now, reason)
            return
        if not arm_clear:
            self.clear_since = None
            self._reject(now, "ARM_NOT_CLEAR")
            return
        if self.clear_since is None:
            self.clear_since = now
            if observation is None:
                self._reject(now, "AWAITING_BASKET_FRAME")
        if observation is not None:
            return self._observe(now, observation)
        if (self.confirmed_frames and self.last_frame is not None
                and now - self.last_frame > self.max_frame_gap_s + self.epsilon):
            self._reject(now, "FRAME_GAP")

    def receipt(self):
        return deepcopy({
            "round_id": self.round_id, "target": self.target, "bed": self.bed, "state": self.state,
            "failure_reason": self.failure_reason, "last_rejection": self.last_rejection,
            "confirmed_frames": self.confirmed_frames,
            "dock_hold_started_sim_s": self.dock_since, "arm_clear_since_sim_s": self.clear_since,
            "first_confirmed_stamp_s": self.first_confirmed_frame, "last_frame_stamp_s": self.last_frame,
            "events": self.events, "commands": self.commands,
            "limits": {"dock_hold_s": self.dock_hold_s, "dock_timeout_s": self.dock_timeout_s,
                       "loading_timeout_s": self.loading_timeout_s, "verify_timeout_s": self.verify_timeout_s,
                       "min_frames": self.min_frames, "confirmation_s": self.confirmation_s,
                       "max_state_gap_s": self.max_state_gap_s,
                       "max_frame_age_s": self.max_frame_age_s, "max_frame_gap_s": self.max_frame_gap_s,
                       "center_drift_m": self.center_drift_m},
        })
