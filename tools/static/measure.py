"""Measure a posture through the existing recording connection."""
import math
import statistics

from hardware_limits import WALKING_JOINTS


def measure_static(nao, seconds=5.0, settle_seconds=1.0, pose_name="current"):
    """Keep the caller's commands active and record the current pose.

    The Nao must already be positioned on a RecordedRobot. Return the number
    of measured frames, or None if stopped. The caller owns release and export.
    """
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(settle_seconds) or settle_seconds < 0:
        raise ValueError("Invalid measurement or settling duration")
    robot = nao.robot
    robot.phase = pose_name + "_settle"
    until = robot.received + settle_seconds
    while robot.received < until:
        if not nao.update():
            return None

    robot.phase = pose_name + "_static"
    start = robot.received
    robot.write("static_start", start, pose=pose_name)
    first_frame = robot.frames
    while robot.received - start < seconds:
        if not nao.update():
            return None
    return robot.frames - first_frame


def record_static(robot, duration, relaxed_exchange=False, cue_at=None):
    robot.read()
    start = previous = robot.received
    intervals = []
    while previous - start < duration:
        if relaxed_exchange:
            positions = robot.last_packet["Position"]
            if len(positions) != len(robot.joints) or not all(map(math.isfinite, positions)):
                raise ValueError("Invalid encoder data for the relaxed response packet")
            robot.phase = "baseline"
            robot.commands["Position"] = list(positions)
            robot.send()  # Robot initializes every stiffness to zero.
        robot.read()
        intervals.append(1000 * (robot.received - previous))
        previous = robot.received
        if cue_at is not None and previous-start >= cue_at:
            print("Rotate about the specified axis now; finish and hold.", flush=True)
            cue_at = None
    print("{} frames, median interval {:.2f} ms, longest {:.2f} ms".format(
        robot.frames, statistics.median(intervals), max(intervals)))


def hold_support_pose(robot, args, limits):
    """Measure tracking at a fixed, externally supported pose under a known foot load."""
    first = robot.read()
    indices = [robot.joints.index(name) for name in WALKING_JOINTS]
    start = robot.received
    status = first.get("Status")
    positions = first["Position"]
    if len(positions) != len(robot.joints) or not all(map(math.isfinite, positions)):
        raise ValueError("Invalid initial encoder positions")
    robot.commands["Position"] = list(positions)
    robot.phase = "support_hold"
    try:
        while robot.received - start < args.seconds:
            packet = robot.last_packet
            for name, i in zip(WALKING_JOINTS, indices):
                low, high = limits[name]
                if not low <= packet["Position"][i] <= high:
                    raise ValueError("Supported pose outside limit for " + name)
                if status is not None and (packet.get("Status") is None or packet["Status"][i] != status[i]):
                    raise RuntimeError("Actuator status changed for " + name)
                robot.commands["Stiffness"][i] = (args.active_stiffness[name]
                    if hasattr(args, "active_stiffness") else args.stiffness)
            robot.send()
            robot.read()
    finally:
        robot.phase = "release"
        robot.commands["Stiffness"] = [0.] * len(robot.joints)
        robot.send()
