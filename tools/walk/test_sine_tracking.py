"""Offline W01 loop tests. From tools run python -m unittest walk.test_sine_tracking."""
import csv
import json
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

from hardware_config import CONFIG, load_config, sine_tracking
from hardware_limits import WALKING_JOINTS, walking_limits
from hardware_trace import export
from sine_expert import sine_targets
from . import measure
from .batch import plan_walks


class InlineWorker:
    def submit(self, fn, *args):
        result = Future()
        result.set_result(fn(*args))
        return result


class FakeRobot:
    joints = WALKING_JOINTS

    def __init__(self, errors=(), intervals=None):
        self.frames = 0
        self.received = 0.
        self.errors = errors
        self.intervals = intervals or {}
        self.events = []
        self.sent = []
        self.commands = dict(Position=[0.] * 11, Stiffness=[0.] * 11)
        for name, angle in zip(measure.WIRE_SLOTS, measure.DEFAULT_POSE):
            self.commands["Position"][self.joints.index(name)] = float(angle)

    def read(self):
        self.frames += 1
        n = len(self.sent)
        self.received += self.intervals.get(n, .012)
        q = self.commands["Position"].copy()
        if n in self.errors:
            q[self.joints.index("LKneePitch")] += .12
        packet = dict(Position=q, Angles=[0., 0.], Accelerometer=[0., 0., -9.81],
                      Gyroscope=[0.] * 3, FSR=[.6] * 8)
        self.write("feedback", self.received, frame=self.frames, sensors=packet)
        return packet

    def send(self):
        pose = self.commands["Position"].copy()
        if self.phase == "sine_walk":
            self.sent.append(pose)
        self.write("command", self.received, position=pose, phase=self.phase,
                   sent=self.received, stiffness=self.commands["Stiffness"].copy())

    def write(self, event, t, **data):
        self.events.append(dict(event=event, t=t, **data))

    def records(self, kind):
        return [r for r in self.events if r["event"] == kind]


class TrackingTests(unittest.TestCase):
    def simulate(self, robot, startup_only=False, period=552):
        cfg = load_config()
        cfg["walk"]["sine_cycle_ms"] = period
        cfg["walk"]["sine_tracking"] = dict(startup_only=startup_only, startup_frames=8,
                                             max_error_rad=.1, max_repeats=6)
        args = Namespace(mode="sine-walk", fsr_unit=None, accel_signs=None, gyro_signs=None,
                         seconds=3., stand_first=False, output="unused.csv", stiffness=None)
        trial, = plan_walks(args, cfg)
        settings = dict(vars(trial), slots=measure.LEG_SLOTS, period_s=.04, startup_timeout_s=5.,
                        velocity_estimation="offline", standing_velocity="online", sine_walk_stop_ms=40)
        robot.write("session", 0., settings=settings)
        robot.write("layout", 0., joints=robot.joints)
        limits = walking_limits(CONFIG.with_name("walking_joint_limits.json"))
        with patch.object(measure.time, "monotonic", lambda: robot.received):
            return measure._walk_loop(robot, trial, sine_targets, limits, None,
                                      InlineWorker(), measure.sine_start_pose())

    def test_repeat_and_resume(self):
        robot = FakeRobot({2, 3})
        self.assertEqual(self.simulate(robot), 248)
        self.assertEqual(len(robot.sent), 250)
        self.assertEqual(robot.sent[1:4], [robot.sent[1]] * 3)
        self.assertNotEqual(robot.sent[3], robot.sent[4])
        self.assertEqual([r["repeats"] for r in robot.records("sine_tracking_hold")], [1, 2])
        targets = robot.records("sine_target")
        self.assertAlmostEqual(targets[46]["gait_elapsed_s"], .576)
        self.assertEqual(targets[46]["gait_phase"], 0.)
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "trace.jsonl"
            src.write_text("".join(json.dumps(r) + "\n" for r in robot.events))
            dest = src.with_suffix(".csv")
            export(src, dest)
            with dest.open() as f:
                holds = [r for r in csv.DictReader(f) if r["hold_frame"]]
            self.assertEqual([r["hold_repeats"] for r in holds], ["1", "2"])
            self.assertEqual(holds[0]["hold_joint"], "LKneePitch")
            self.assertEqual(int(holds[0]["hold_frame"]) + 1, int(holds[0]["frame"]))

    def test_scope_and_phase_wrap(self):
        for only, expected in ((True, [8]), (False, [8, 9, 47])):
            robot = FakeRobot({8, 10, 49})
            self.simulate(robot, only)
            self.assertEqual([r["step"] for r in robot.records("sine_tracking_hold")], expected)

    def test_limit(self):
        robot = FakeRobot(range(2, 10))
        with self.assertRaisesRegex(RuntimeError, "LKneePitch.*6 repeats"):
            self.simulate(robot)
        self.assertEqual(len(robot.sent), 8)
        self.assertEqual(robot.records("sine_tracking_stop")[0]["repeats"], 6)

    def test_gap_and_stop(self):
        robot = FakeRobot({2}, {2: .024})
        self.simulate(robot)
        self.assertEqual(len(robot.records("sine_feedback_gap")), 1)
        self.assertFalse(robot.records("sine_tracking_hold"))
        for gaps in ({2: .040}, {2: .024, 3: .024}):
            with self.assertRaisesRegex(RuntimeError, "Missing or late"):
                self.simulate(FakeRobot({2, 3}, gaps))

    def test_half_speed_and_validation(self):
        robot = FakeRobot()
        self.assertEqual(self.simulate(robot, period=1104), 250)
        self.assertAlmostEqual(robot.records("sine_target")[92]["gait_elapsed_s"], 1.104)
        for key, value in (("startup_only", 0), ("startup_frames", -1),
                           ("max_error_rad", float("nan")), ("max_repeats", 0)):
            settings = load_config()["walk"]
            settings["sine_tracking"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                sine_tracking(settings)
