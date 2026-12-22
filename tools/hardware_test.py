"""Record NAO V6 LoLA feedback and test unloaded joints one at a time."""

import argparse
import math
import sys
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path

from Nao import Nao
from hardware_config import load_config, output_location, result_name
from hardware_limits import JOINTS, WALKING_JOINTS, walking_limits
from hardware_log import CycleTiming, MemoryTrace
from hardware_trace import motion_interval_issue
from motion.measure import run_joint
from static.measure import measure_static, record_static, hold_support_pose
from lola import Robot


class RecordedRobot(Robot):
    """Pass this to Nao(robot=...) to record an existing motion on one socket."""

    def __init__(self, path, metadata):
        self.traces = []
        self.startup_ms = None
        self.phase = "initial"
        self.csv_path = Path(path)
        if self.csv_path.suffix.lower() != ".csv":
            self.csv_path = self.csv_path.with_suffix(".csv")
        if self.csv_path.exists():
            raise FileExistsError("CSV already exists: {}".format(self.csv_path))
        self.csv_joint = metadata.get("joint")
        self.posture_trial = metadata.get("mode") == "motion"
        if self.posture_trial:
            report = self.csv_path.with_name(self.csv_path.stem + "_timing.json")
            if report.exists():
                raise FileExistsError("Timing report already exists: {}".format(report))
        self.posture_stiffness = metadata.get("joint_stiffness")
        self.prewalk = metadata.get("mode") in ("static", "imu-axis", "support", "joint", "walking-joints")
        if self.prewalk:
            from prewalk_analysis import result_paths
            for output in result_paths(self.csv_path, self.csv_joint):
                if output.exists():
                    raise FileExistsError("Analysis output already exists: {}".format(output))
        self.frames = 0
        self.log = MemoryTrace(self.csv_path)
        self.traces.append(self.log)
        self.timing = CycleTiming()
        try:
            self.write("session", time.monotonic(), settings=metadata)
            super().__init__()
            self.socket.settimeout(1.0)
            self.write("layout", time.monotonic(), joints=self.joints)
        except BaseException:
            self.close()
            raise
        self.last_packet = {}

    @staticmethod
    @contextmanager
    def reserve_posture(trial):
        """Open the next trace before LoLA starts. Discard unused reservations."""
        csv_path = Path(trial.output)
        if csv_path.exists():
            raise FileExistsError("CSV already exists: {}".format(csv_path))
        report = csv_path.with_name(csv_path.stem + "_timing.json")
        if report.exists():
            raise FileExistsError("Timing report already exists: {}".format(report))
        log = MemoryTrace(csv_path)
        try:
            yield log
        finally:
            log.close()

    def next_posture(self, trial, new_log, startup_ms=None):
        """Start a new motion trace without closing LoLA or exporting mid-hold."""
        self.traces.append(new_log)
        self.log = new_log
        self.csv_path = Path(trial.output)
        self.frames = 0
        self.startup_ms = startup_ms
        # The last hold reply is the initial sensor sample for this action.
        self.phase = "initial"
        self.write("session", self.received, settings=vars(trial))
        self.write("layout", self.received, joints=self.joints)
        self.write("feedback", self.received, frame=1, sensors=self.last_packet)
        self.frames = 1

    def write(self, kind, timestamp, **fields):
        if self.phase == "posture_hold" and kind in ("feedback", "command"):
            return
        self.log.record(dict(event=kind, t=timestamp, **fields))
        if kind in ("sine_target", "bc_decision", "sine_feedback_gap", "bc_feedback_gap"):
            self.timing.mark(kind + "_trace", time.monotonic())

    def read(self):
        read_start = time.monotonic()
        packet = super().read()
        now = time.monotonic()
        interval = self.timing.receive(now, read_start)
        previous = getattr(self, "received", None)
        self.received = now
        self.last_packet = packet
        if interval is not None and self.phase != "posture_hold":
            self.write("cycle_timing", now, frame=self.frames, phase=self.phase, **interval)
        self.timing.mark("timing_trace", time.monotonic())
        issue = (motion_interval_issue(now - previous)
                 if self.posture_trial and previous is not None and self.phase != "posture_hold" else "")
        if issue:
            self.write("feedback", now, frame=self.frames + 1, sensors=packet,
                       timing_issue=issue, interval_ms=1000 * (now - previous))
        else:
            self.write("feedback", now, frame=self.frames + 1, sensors=packet)
        self.timing.mark("feedback_trace", time.monotonic())
        self.frames += 1
        return packet

    def send(self):
        started = time.monotonic()
        super().send()
        sent = time.monotonic()
        self.timing.mark("control", started)
        self.timing.mark("send", sent)
        if self.startup_ms is not None:
            # Report only after sending, including a release if startup failed.
            timing, self.startup_ms = self.startup_ms, None
            timing["feedback_to_send"] = (started - self.received) * 1000
            timing["send"] = (sent - started) * 1000
            self.write("expert_startup", started, durations_ms=timing, phase=self.phase)
        self.write("command", started, sent=sent, phase=self.phase,
                   position=self.commands["Position"], stiffness=self.commands["Stiffness"])
        self.timing.mark("command_trace", time.monotonic())

    def close(self):
        if self.log.closed:
            return
        try:
            if hasattr(self, "socket"):
                super().close()
        finally:
            self.timing.close()
            # Finish every reserved posture even if another export fails.
            with ExitStack() as stack:
                for trace in reversed(self.traces):
                    stack.callback(trace.close)


def run_standing_static(args):
    from action import sit, stand
    from bc.bc_forward_005.release_guard import guarded_robot

    settings = dict(vars(args), csv_phase="standing_static", settle_seconds=1.0)
    with guarded_robot(RecordedRobot, args.output, settings) as robot:
        nao = Nao(robot=robot, handle_sigint=False)
        robot.phase = "sit"
        if not sit(nao):
            return
        robot.phase = "stand"
        if not stand(nao):
            return

        samples = measure_static(nao, args.seconds, settle_seconds=settings["settle_seconds"], pose_name="standing")
        if samples is not None:
            robot.write("test_complete", robot.received, samples=samples)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Both motion and legacy prewalk spellings use the same joint parsers and log formats.
    if len(argv) >= 2 and argv[0] == "motion" and argv[1] in ("joint", "walking-joints"):
        argv.pop(0)
    if argv[:2] == ["motion", "all"]:
        argv[:2] = ["motion-all"]
    if argv[:2] == ["walk", "all"]:
        argv[:2] = ["walk-all"]
    groups = {"prewalk": ("static", "imu-axis", "support", "joint", "walking-joints"), "walk": ("sine-walk", "bc-walk")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = ("Use motion joint for one joint or motion walking-joints for all leg actuators. "
                     "The prewalk group also accepts both tests. Walk defaults to sine-walk.")
    group = argv.pop(0) if argv and argv[0] in groups else None
    if group == "walk" and argv[:1] in (["-h"], ["--help"]):
        print("hardware_test.py walk {sine-walk,bc-walk,all} ... (default: sine-walk)")
        return
    if group == "walk" and (not argv or argv[0].startswith("-")):
        argv.insert(0, "sine-walk")
    if group and (not argv or argv[0] in ("-h", "--help")):
        print("hardware_test.py {} {{{}}} ...".format(group, ",".join(groups[group])))
        return
    if group and argv[0] not in groups[group]:
        parser.error("{} supports: {}".format(group, ", ".join(groups[group])))
    modes = parser.add_subparsers(dest="mode")
    motion = modes.add_parser("motion", help="record a named action or joint response",
                              epilog="Use motion all --help for the full suite, or motion joint / motion walking-joints for joint tests.")
    motion.add_argument("action", choices=("sit", "sit-stand", "stand-to-expert"))
    static = modes.add_parser("static", help="sit, stand, then record feedback while holding upright")
    static_mode = static.add_mutually_exclusive_group()
    static_mode.add_argument("--read-only", action="store_true", help="record the current pose without commanding motion")
    imu = modes.add_parser("imu-axis", help="record a known manual torso rotation following a stationary baseline")
    imu.add_argument("--axis", required=True, choices=("x", "y", "z"))
    imu.add_argument("--angle-deg", type=float, required=True, help="independently measured signed rotation in degrees")
    support = modes.add_parser("support", help="record an externally supported stationary load condition")
    support.add_argument("--condition", required=True, choices=["balanced", "left-loaded", "right-loaded", "unloaded"])
    support.add_argument("--reference-load-n", type=float, help="independently measured total load on both feet")
    support.add_argument("--stiffness", type=float, help="hold the measured leg pose with this stiffness")
    support.add_argument("--hold", action="store_true", help="hold the leg pose with configured joint stiffness")
    support.add_argument("--limits-file", default=str(Path(__file__).with_name("walking_joint_limits.json")))
    static.add_argument("--reference-accel", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="independently known stationary acceleration in raw sensor axes (m/s^2)")
    for mode in (static, support, imu):
        mode.add_argument("--seconds", type=float, help="override static.seconds for this recording")
        flags = static_mode if mode is static else mode
        flags.add_argument("--relaxed-exchange", action="store_true",
                           help="record the current pose while replying with zero stiffness")
    joint = modes.add_parser("joint", help="test one externally supported, unloaded joint")
    joint.add_argument("--joint", choices=JOINTS, required=True)
    joint.add_argument("--limits", nargs=2, type=float, metavar=("MIN_RAD", "MAX_RAD"),
                       help="override leg limits in radians, required for HeadYaw")
    joint.add_argument("--limits-file", default=str(Path(__file__).with_name("walking_joint_limits.json")))
    batch = modes.add_parser("walking-joints", help="test all 11 unloaded leg actuators in sequence")
    suite = modes.add_parser("motion-all", prog="hardware_test.py motion all", help="run all 36 motion trials")
    for mode in (batch, suite):
        mode.add_argument("--limits-file", default=str(Path(__file__).with_name("walking_joint_limits.json")),
                          help="per-joint angle limits in radians for the supported test posture")
        mode.add_argument("--output", help="override the configured batch output directory")
    sine = modes.add_parser("sine-walk", help="test the original forward sine expert with external support")
    entry = sine.add_mutually_exclusive_group()
    entry.add_argument("--stand-first", action="store_true", default=None,
                       help="sit, stand, hold the upright pose, then start walking on Enter")
    entry.add_argument("--no-stand-first", dest="stand_first", action="store_false",
                       help="start from an already supported standing pose")
    bc = modes.add_parser("bc-walk", help="test the 005 forward BC Actor with external support")
    walk_suite = modes.add_parser("walk-all", prog="hardware_test.py walk all", help="run W01 sine then W02 BC")
    walk_suite.add_argument("--output", help="override the configured batch output directory")
    for mode in (sine, bc, walk_suite):
        mode.add_argument("--seconds", type=float, help="override configured gait duration after preparation")
        mode.add_argument("--stiffness", type=float, help="override configured walking leg stiffness")
        mode.add_argument("--accel-signs", type=int, nargs=3, choices=(-1, 1),
                    help="multiply raw xyz by these signs to obtain torso-frame specific force")
        mode.add_argument("--gyro-signs", type=int, nargs=3, choices=(-1, 1),
                    help="multiply raw xyz by these signs to obtain torso-frame angular velocity")
        mode.add_argument("--limits-file", default=str(Path(__file__).with_name("walking_joint_limits.json")))
    for mode in (joint, batch, suite):
        mode.add_argument("--stiffness", type=float, help="override configured single-joint test stiffness")
        if mode is not suite:
            waves = ["smooth", "step", "sine"] + (["all"] if mode is batch else [])
            mode.add_argument("--waveform", choices=waves, help="override motion.waveform")
        mode.add_argument("--amplitude", type=float, help="override the configured excursion in radians")
        mode.add_argument("--repeats", type=int, help="override motion.repeats")
    for mode in (static, support, imu, joint, batch, suite, sine, bc, walk_suite):
        mode.add_argument("--fsr-unit", choices=("kg", "N"), help="override the configured raw FSR unit")
    for mode in (static, support, imu, joint, batch, bc, sine, motion, suite, walk_suite):
        mode.add_argument("--note", default="", help="robot, software, posture, support, floor and battery")
    for mode in (static, support, imu, joint, bc, sine, motion):
        mode.add_argument("--output", help="override the configured JSONL or CSV path (both are saved)")
    args = parser.parse_args(argv)
    if args.mode is None:
        parser.error("select a prewalk, motion or walk test")
    try:
        config = load_config()
        args.joint_stiffness = config["stiffness"]
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error("hardware_test_config.json: {}".format(error))
    if hasattr(args, "fsr_unit") and args.fsr_unit is None:
        args.fsr_unit = config["fsr_unit"]
    if args.mode in ("static", "imu-axis", "support") and args.seconds is None:
        args.seconds = config["static"]["seconds"]
    if args.mode in ("motion", "joint", "walking-joints", "motion-all"):
        settings = config["motion"]
        args.motion_seconds = settings["seconds"]
        if args.mode != "motion":
            if args.amplitude is None:
                args.amplitude = settings["all_amplitude" if args.mode == "motion-all" else "amplitude"]
            if args.repeats is None:
                args.repeats = settings["repeats"]
            if args.mode != "motion-all" and args.waveform is None:
                args.waveform = settings["waveform"]
    if args.mode == "joint" and args.limits is None:
        if args.joint not in WALKING_JOINTS:
            parser.error("--limits is required for " + args.joint)
        try:
            args.limits = walking_limits(args.limits_file)[args.joint]
        except (OSError, ValueError) as error:
            parser.error(str(error))
    override = getattr(args, "stiffness", None)
    if override is not None and not 0 < override <= 1:
        parser.error("--stiffness must be in (0, 1]")
    driven_legs = args.mode in ("sine-walk", "bc-walk", "walk-all", "motion-all", "walking-joints")
    active_support = args.mode == "support" and (args.hold or override is not None)
    if args.mode == "joint" or driven_legs or active_support:
        names = [args.joint] if args.mode == "joint" else WALKING_JOINTS
        args.active_stiffness = {name: args.joint_stiffness[name] if override is None else override for name in names}
        if any(value == 0 for value in args.active_stiffness.values()):
            parser.error("active joint tests, support holds and walking require positive stiffness for each driven joint")
        if args.mode == "joint":
            args.stiffness = args.active_stiffness[args.joint]
    if args.mode in ("sine-walk", "bc-walk", "walk-all"):
        from walk.batch import run_walk_tests
        run_walk_tests(args, config, RecordedRobot, parser)
        return
    if args.mode in ("static", "imu-axis", "support") and not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be positive and finite")
    if args.mode == "imu-axis" and (args.seconds <= 1 or not math.isfinite(args.angle_deg) or args.angle_deg == 0):
        parser.error("imu-axis requires a nonzero finite angle and more than 1 second including baseline")
    if args.mode == "support" and args.reference_load_n is not None:
        if not math.isfinite(args.reference_load_n) or args.reference_load_n < 0:
            parser.error("--reference-load-n must be finite and nonnegative")
    if active_support:
        if args.relaxed_exchange:
            parser.error("supported hold is incompatible with --relaxed-exchange")
        args.limits_rad = walking_limits(args.limits_file)
    if args.mode == "static" and args.reference_accel and not all(map(math.isfinite, args.reference_accel)):
        parser.error("--reference-accel must be finite")
    if args.mode in ("joint", "walking-joints", "motion-all"):
        if not (0 < args.amplitude <= 0.05 and args.repeats > 0):
            parser.error("require amplitude in (0, 0.05] and positive repeats")
        if args.mode == "joint" and (not all(map(math.isfinite, args.limits)) or args.limits[0] >= args.limits[1]):
            parser.error("require finite, ordered joint limits in radians")
    explicit_output = args.output is not None
    try:
        if not explicit_output:
            args.output = output_location(args, config)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as error:
        parser.error("configured output: {}".format(error))
    if args.mode in ("walking-joints", "motion-all"):
        try:
            limits = walking_limits(args.limits_file)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        directory = Path(args.output)
        if explicit_output:
            directory.mkdir(parents=True, exist_ok=False)
        full_suite = args.mode == "motion-all"
        names = config["outputs"]["motion"]
        planned = []
        if full_suite:
            from motion.batch import run_posture_trials
            for number, action in enumerate(("sit", "sit-stand", "stand-to-expert"), 1):
                stem = result_name(names, "suite-trial", number=number, name=result_name(names, action))
                planned.append(argparse.Namespace(mode="motion", action=action, note=args.note,
                               motion_seconds=args.motion_seconds,
                               joint_stiffness=args.joint_stiffness, output=str(directory / (stem + ".csv"))))
            waves = ["step", "smooth", "sine"]
        else:
            waves = ["smooth", "step", "sine"] if args.waveform == "all" else [args.waveform]
        number = 4
        for joint_name in WALKING_JOINTS:
            for wave in waves:
                trial = argparse.Namespace(**vars(args))
                trial.mode = "walking-joints"
                trial.joint = joint_name
                trial.stiffness = args.active_stiffness[joint_name]
                trial.waveform = wave
                trial.limits = limits[joint_name]
                stem = result_name(names, "joint", joint=joint_name, waveform=wave)
                if full_suite:
                    stem = result_name(names, "suite-trial", number=number, name=stem)
                    number += 1
                trial.output = str(directory / (stem + ".jsonl"))
                planned.append(trial)
        stems = {Path(trial.output).stem.casefold() for trial in planned}
        if len(stems) != len(planned):
            parser.error("configured batch filenames must be distinct for every trial")
        if full_suite:
            run_posture_trials(planned[:3], RecordedRobot, limits)
        for trial in planned[3:] if full_suite else planned:
            print("Testing {} ({})".format(trial.joint, trial.waveform), flush=True)
            run_trial(trial)
        if full_suite:
            print("Completed M01-M36. Results: {}".format(directory.resolve()))
        return
    run_trial(args)


def run_trial(args):
    if args.mode == "static" and not args.read_only and not args.relaxed_exchange:
        run_standing_static(args)
        return
    if args.mode == "motion":
        from bc.bc_forward_005.release_guard import guarded_robot
        from motion.batch import record_posture
        with guarded_robot(RecordedRobot, args.output, vars(args)) as robot:
            nao = Nao(robot=robot, handle_sigint=False)
            record_posture(nao, args)
        return
    robot = RecordedRobot(args.output, vars(args))
    try:
        if args.mode == "support" and (args.hold or args.stiffness is not None):
            hold_support_pose(robot, args, args.limits_rad)
        elif args.mode == "imu-axis":
            print("Hold still for the first second, then turn once and hold the final orientation.", flush=True)
            record_static(robot, args.seconds, args.relaxed_exchange, cue_at=1.)
        elif args.mode in ("static", "support"):
            record_static(robot, args.seconds, args.relaxed_exchange)
        else:
            run_joint(robot, args)
        if not robot.log.closed:
            robot.write("test_complete", time.monotonic())
    finally:
        robot.close()


if __name__ == "__main__":
    main()
