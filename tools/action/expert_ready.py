"""Move from the supported stand to phase zero of the sine expert."""
from pathlib import Path
import time

import numpy as np

from bc.bc_forward_005.interface import DEFAULT_POSE, DT, sample
from hardware_trace import MOTION_INTERVAL_S
from sine_expert import sine_targets
from ._posture import begin
from .pose_config import sine_expert_start, UPRIGHT


LEG_SLOTS = [side + joint for side in ("L", "R")
             for joint in ("HipYawPitch", "HipRoll", "HipPitch", "KneePitch", "AnklePitch", "AnkleRoll")]
WIRE_SLOTS = ["LHipYawPitch" if name == "RHipYawPitch" else name for name in LEG_SLOTS]
UPRIGHT_POSE = np.array([UPRIGHT[name] for name in WIRE_SLOTS])
UPRIGHT_APPROACH_STEPS = 50
SETTLE_STEPS = 64


def sine_start_pose(controller=sine_targets, amplitudes=None):
    """Return the configured start in wire order and check the gait handoff."""
    pose = sine_expert_start(amplitudes)
    ready = np.array([pose[name] for name in WIRE_SLOTS], dtype=np.float32)
    if not np.allclose(ready, sample(controller(0.), ready.shape), rtol=0., atol=1e-6):
        raise ValueError("SINE_EXPERT_START differs from the sine controller at phase zero")
    return ready


def check_walking_bounds(q, tilt, lower, upper, frame, phase):
    if np.max(np.abs(tilt)) <= .45 and np.all(q >= lower) and np.all(q <= upper):
        return
    issues = ["{}={:+.4f} rad (limit +/-0.45)".format(axis, value)
              for axis, value in zip(("roll", "pitch"), tilt) if abs(value) > .45]
    for name, angle, lo, hi in zip(WIRE_SLOTS, q, lower, upper):
        if angle < lo or angle > hi:
            issues.append("{}={:+.4f} rad (range {:+.4f} to {:+.4f})".format(name, angle, lo, hi))
    raise ValueError("Walking bounds exceeded at frame {} ({}): {}".format(
        frame, phase, ", ".join(dict.fromkeys(issues))))


class ExpertPreparation:
    """Same per-frame trajectory for standalone use and the walking test."""
    def __init__(self, q, loads, ready_pose, seconds=None):
        self.start = q.copy()
        self.ready = ready_pose
        self.approach_steps = 0
        self.transition_seconds = seconds["expert_transition"] if seconds else 1.
        self.hold_seconds = seconds["expert_hold"] if seconds else SETTLE_STEPS * DT - 1.
        self.phase = "sine_prepare"
        if np.max(np.abs(q - DEFAULT_POSE)) > .10:
            if np.max(np.abs(q - UPRIGHT_POSE)) > .10:
                raise ValueError("Start outside both supported sine entry poses")
            if np.any(loads <= 0):
                raise ValueError("Both feet must be loaded for the upright approach")
            self.approach_steps = UPRIGHT_APPROACH_STEPS
            self.phase = "sine_crouch"
        self.approach_seconds = self.approach_steps * DT
        if seconds and self.approach_steps:
            self.approach_seconds = seconds["expert_crouch"]

    def target(self, elapsed, q, loads, commanded):
        approach = self.approach_seconds
        if self.phase == "sine_crouch":
            if np.max(np.abs(q-commanded)) > .10 or np.any(loads <= 0):
                raise ValueError("Lost target tracking or foot loading during upright approach")
        if elapsed < approach:
            start, end = self.start, DEFAULT_POSE
            u = elapsed / approach
        else:
            if self.phase == "sine_crouch" and np.max(np.abs(q-DEFAULT_POSE)) > .10:
                raise ValueError("Legs did not reach the supported crouch")
            self.phase = "sine_prepare"
            start, end = (DEFAULT_POSE if self.approach_steps else self.start), self.ready
            u = min(1., (elapsed - approach) / self.transition_seconds)
        return start + u*u*(3.-2.*u)*(end-start)

    def check_ready(self, q):
        if np.max(np.abs(q-self.ready)) > .10:
            raise ValueError("Legs did not reach phase-zero pose")


def expert_targets(limits):
    """Resolve and validate fixed targets independently of live feedback."""
    if limits is None:
        from hardware_limits import walking_limits
        limits = walking_limits(Path(__file__).resolve().parents[1] / "walking_joint_limits.json")
    lo, hi = np.asarray([limits[name] for name in WIRE_SLOTS]).T
    lo, hi = lo + .001, hi - .001
    ready = sine_start_pose()
    if not np.all((lo <= DEFAULT_POSE) & (DEFAULT_POSE <= hi) & (lo <= ready) & (ready <= hi)):
        raise ValueError("Preparation targets outside effective leg limits")
    return lo, hi, ready


def stand_to_expert(nao, stiffness=None, limits=None, seconds=None, *,
                    targets=None, indices=None, timing=None):
    """Move the legs, hold phase zero, then return to the caller."""
    if stiffness is not None and not 0 < stiffness <= 1:
        raise ValueError("stiffness must be in (0, 1]")
    lo, hi, ready = targets if targets is not None else expert_targets(limits)
    if not begin(nao):
        return False
    if stiffness is not None:
        for name in WIRE_SLOTS:
            nao.jointStiffnessData[name] = stiffness
    if indices is None:
        indices = [nao.robot.joints.index(name) for name in WIRE_SLOTS]
    prep = None
    frame = 0
    while True:
        frame += 1
        if frame == 1 and timing is not None:
            checking = time.monotonic()
            timing["feedback_to_checks"] = (checking - nao.robot.received) * 1000
        packet = nao.last_packet
        q = sample(packet["Position"], (len(nao.robot.joints),))[indices]
        tilt = sample(packet["Angles"], (2,))
        loads = sample(packet["FSR"], (8,)).reshape(2, 4).sum(axis=1)
        status = packet.get("Status")
        if status is not None:
            status = sample(status, (len(nao.robot.joints),))[indices]
        check_walking_bounds(q, tilt, lo, hi, frame, "expert preparation")
        # Use the same receipt timestamp as the JSONL/CSV, before logging overhead.
        now = getattr(nao.robot, "received", nao.feedback_time)
        if prep is None:
            if timing is not None:
                checked = time.monotonic()
                timing["sensor_checks"] = (checked - checking) * 1000
            # Always seed the trajectory and status baseline from the live start frame.
            prep = ExpertPreparation(q, loads, ready, seconds)
            previous = now
            elapsed = 0.
            initial_status = status
            commanded = q.copy()
            if timing is not None:
                initialized = time.monotonic()
                timing["trajectory_init"] = (initialized - checked) * 1000
        elif not np.array_equal(status, initial_status):
            raise RuntimeError("Leg actuator status changed at expert frame {}: {} -> {}".format(
                frame, initial_status, status))
        else:
            interval = now - previous
            if not np.isfinite(interval) or interval <= 0:
                raise RuntimeError("Invalid feedback clock at expert frame {}".format(frame))
            # Keep the actual interval in the trace. Do not skip ahead in the
            # trajectory to catch up with a delayed packet.
            elapsed += min(interval, MOTION_INTERVAL_S)
        if elapsed >= prep.approach_seconds + prep.transition_seconds + prep.hold_seconds:
            prep.check_ready(q)
            return True
        commanded = prep.target(elapsed, q, loads, commanded)
        nao.robot.phase = prep.phase
        for name, angle in zip(WIRE_SLOTS, commanded):
            nao.jointMotorData[name] = float(angle)
        if frame == 1 and timing is not None:
            timing["first_target"] = (time.monotonic() - initialized) * 1000
        previous = now
        if not nao.update():
            return False
