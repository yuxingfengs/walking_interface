"""Record an action or a single-joint response on a physical NAO."""
import math

from Nao import Nao


def measure_action(nao, action, name=None, **options):
    """Run one action on the caller's RecordedRobot and mark its measured frames."""
    robot = nao.robot
    name = name or action.__name__
    robot.phase = name
    first_frame = robot.frames
    robot.write("action_start", robot.received, action=name, frame=first_frame)
    if not action(nao, **options):
        return None
    samples = robot.frames - first_frame
    robot.write("action_end", robot.received, action=name, frame=robot.frames, samples=samples)
    return samples


def offset(t, waveform, amplitude, period=None):
    if period is None:
        period = 2.0 if waveform == "sine" else 4.0
    phase = (t % period) / period
    if waveform == "sine":
        return amplitude * math.sin(2 * math.pi * phase)
    # Each quarter of a cycle moves between two consecutive levels.
    segment = min(3, int(phase * 4))
    fraction = phase * 4 - segment
    levels = (0, 1, 0, -1, 0)
    if waveform == "step":
        return amplitude * levels[segment + 1]
    blend = fraction ** 2 * (3 - 2 * fraction)
    return amplitude * (levels[segment] + blend * (levels[segment + 1] - levels[segment]))


def run_joint(robot, args):
    # In a batch, Ctrl+C must unwind the entire sequence after releasing the joint.
    nao = Nao(robot=robot, handle_sigint=args.mode != "walking-joints")
    name = args.joint
    index = robot.joints.index(name)
    origin = nao.jointSensorData[name]
    low, high = args.limits
    if not all(math.isfinite(nao.jointSensorData[j]) for j in robot.joints):
        raise ValueError("Invalid initial encoder data")
    if not low <= origin - args.amplitude <= origin + args.amplitude <= high:
        raise ValueError("Measured start and requested excursion exceed the supplied limits")
    nao.setStiffness(0.0)
    nao.jointMotorData.update(nao.jointSensorData)
    nao.jointStiffnessData[name] = args.stiffness
    status = robot.last_packet.get("Status")
    initial_status = status[index] if status is not None else None
    start = robot.received
    durations = args.motion_seconds
    period = durations[args.waveform]
    baseline = durations["baseline"]
    active_end = baseline + period * args.repeats
    try:
        while nao.update():
            measured = nao.jointSensorData[name]
            if not low <= measured <= high:
                raise ValueError("Encoder left the supplied limits")
            status = robot.last_packet.get("Status")
            if initial_status is not None and (status is None or status[index] != initial_status):
                raise RuntimeError("Test joint status changed")
            elapsed = robot.received - start
            if elapsed >= active_end + durations["return_hold"]:
                break
            robot.phase = "baseline" if elapsed < baseline else "return_hold"
            target = origin
            if baseline <= elapsed < active_end:
                motion_time = elapsed - baseline
                robot.phase = "{}_{}".format(args.waveform, int(motion_time // period) + 1)
                target += offset(motion_time, args.waveform, args.amplitude, period)
                if not low <= target <= high:
                    raise ValueError("Command left the supplied limits")
            nao.jointMotorData[name] = target
    finally:
        if not robot.log.closed:
            # Release before waiting for any further feedback, even on a read error.
            robot.phase = "release"
            robot.commands["Stiffness"] = [0.0] * len(robot.joints)
            robot.send()
