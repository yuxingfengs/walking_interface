"""Test the phase-only sine gait or the 005 BC Actor on the physical LoLA layout."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
from pathlib import Path
import time

import numpy as np

from action.expert_ready import (ExpertPreparation, LEG_SLOTS, SETTLE_STEPS, UPRIGHT_APPROACH_STEPS,
                                UPRIGHT_POSE, WIRE_SLOTS, check_walking_bounds, sine_start_pose)
from bc.bc_forward_005.interface import ACTOR_PATH, DEFAULT_POSE, DT, ForwardWalkInput, joint_targets, load_actor, sample
from bc.bc_forward_005.release_guard import guarded_robot
from .batch import LOLA_FRAME_MS, walk_frequency_hz
from .bc_startup import BCStartup


IMU_DT = DT / 2
SINE_DT = LOLA_FRAME_MS / 1000.
PREP_STOP_S = 0.080
WALK_STOP_S = 0.040
STARTUP_TIMEOUT = 5.0


def __getattr__(name):
    # Keep old imports (including bc_forward_005.hardware_walk) config-backed.
    if name == "SINE_FREQUENCY_HZ":
        return walk_frequency_hz("sine-walk")
    if name == "BC_FREQUENCY_HZ":
        return walk_frequency_hz("bc-walk")
    raise AttributeError(name)


def _prepare_sine_start(controller, ready_pose, imu_samples, load_samples, q, seed_time):
    """Validate a snapshot and compute phase zero without touching the live robot."""
    started = time.monotonic()
    window = np.asarray(imu_samples)
    # ForwardWalkInput also checks the stationary IMU window and both foot loads.
    state = ForwardWalkInput(window[:, 0], window[:, 1], q, load_samples)
    initialized = time.monotonic()
    first = sample(controller(0.), ready_pose.shape)
    if not np.allclose(first, ready_pose, rtol=0., atol=1e-6):
        raise ValueError("First sine target differs from the held expert pose")
    finished = time.monotonic()
    timing = dict(estimator_init_ms=(initialized - started) * 1000, seed_time=seed_time,
                  first_target_ms=(finished - initialized) * 1000, velocity_updates=0)
    return first, state, timing, finished


def _advance_sine_start(previous, pair, q, loads, stamp):
    # Runs in the same single worker as initialization, never on the LoLA thread.
    first, state, timing, _ = previous.result()
    started = time.monotonic()
    state.advance(pair[:, 0], pair[:, 1], q, loads)
    velocity = sample(state.body_velocity, (3,))
    timing.update(velocity_updates=timing["velocity_updates"] + 1,
                  standing_velocity_m_s=velocity[:2].tolist(), velocity_time=stamp,
                  velocity_update_ms=(time.monotonic() - started) * 1000)
    return first, state, timing, time.monotonic()


def _tracking_error(tracking, step, last_target, q):
    """Compare live encoders with the last sent W01 pose, before advancing phase."""
    if not tracking or not step or (tracking["startup_only"] and step > tracking["startup_frames"]):
        return None
    errors = np.abs(last_target - q)
    i = int(np.argmax(errors))
    if errors[i] <= tracking["max_error_rad"]:
        return None
    # The two HipYawPitch slots refer to the same physical actuator.
    return dict(joint=WIRE_SLOTS[i], target_rad=float(last_target[i]),
                encoder_rad=float(q[i]), error_rad=float(errors[i]))


def measure_walk(robot, args, controller, limits, held_packet=None, sine_startup=None):
    """Run the specified gait on a connected recorder; return its sent target count.

    With a standing handoff, held_packet is the feedback awaiting a reply.
    Session setup, release, and CSV export belong to the caller.
    """
    sine = args.mode == "sine-walk"
    if sine:
        startup, ready_pose = sine_startup or (ThreadPoolExecutor(max_workers=1), sine_start_pose())
    else:
        startup, ready_pose = BCStartup(), DEFAULT_POSE
    try:
        return _walk_loop(robot, args, controller, limits, held_packet, startup, ready_pose)
    finally:
        if not sine:
            startup.close()
        elif sine_startup is None:
            startup.shutdown(wait=False)


def _walk_loop(robot, args, controller, limits, held_packet, startup, ready_pose):
    sine = args.mode == "sine-walk"
    frequency_hz = args.frequency_hz if hasattr(args, "frequency_hz") else walk_frequency_hz(args.mode)
    cycle_frames = 2 * getattr(args, "sine_step_frames", 0) if sine else 0
    indices = [robot.joints.index(name) for name in WIRE_SLOTS]
    lower, upper = np.asarray([limits[name] for name in WIRE_SLOTS]).T
    lower, upper = lower + .001, upper - .001
    if np.any(lower >= upper) or np.any((DEFAULT_POSE < lower) | (DEFAULT_POSE > upper)):
        raise ValueError("Standing pose must fit the effective leg limits")
    if np.any(ready_pose < lower) or np.any(ready_pose > upper):
        raise ValueError("Initial gait target exceeds effective leg limits")
    # The frozen estimator internally applies the Webots accelerometer mounting transform.
    accel_scale = np.asarray(args.accel_signs) * [1, -1, -1]
    gyro_scale = np.asarray(args.gyro_signs)
    load_scale = 9.80665 if args.fsr_unit == "kg" else 1.
    imu_window = deque(maxlen=25)
    load_window = deque(maxlen=16)
    executed = np.zeros(12, dtype=np.float32)
    state = None
    last_observation_tick = None
    gait_start = None
    gait_delay = 0.
    retimed_at = 0.
    sine_check = None
    first_target = None
    check_timing = None
    last_time = None
    previous_late = False
    tick = 0
    step = 0
    tracking = getattr(args, "sine_tracking", None) if sine else None
    last_target = None
    repeats = 0
    approach_steps = 0
    robot.phase = "sine_prepare" if sine else "bc_settle"
    while True:
        decision = None
        due = None
        gap = None
        hold = None
        # Nao.update() has already read the handoff frame; LoLA expects our reply next.
        read_start = time.monotonic()
        packet = held_packet if last_time is None and held_packet is not None else robot.read()
        now = robot.received
        position = sample(packet["Position"], (len(robot.joints),))
        q = position[indices]
        tilt = sample(packet["Angles"], (2,))
        check_walking_bounds(q, tilt, lower, upper, robot.frames, robot.phase)
        status = packet.get("Status")
        if status is not None:
            status = sample(status, (len(robot.joints),))[indices]
        imu = np.stack((sample(packet["Accelerometer"], (3,)) * accel_scale,
                        sample(packet["Gyroscope"], (3,)) * gyro_scale))
        loads = sample(packet["FSR"], (8,)).reshape(2, 4).sum(axis=1) * load_scale
        if not sine and state is None and np.max(np.abs(q - DEFAULT_POSE)) > .10:
            raise ValueError("Start in the supported BC standing pose (within 0.10 rad per joint)")
        if last_time is None:
            if sine:
                preparation = ExpertPreparation(q, loads, ready_pose)
                approach_steps = preparation.approach_steps
                robot.phase = preparation.phase
            start = now
            motion_start = sample_start = now
            settle_end = start + (approach_steps + SETTLE_STEPS) * DT
            deadline = settle_end + STARTUP_TIMEOUT
            initial_status = status
            if held_packet is None:
                robot.commands["Position"] = position.tolist()
            else:
                for index in indices:
                    robot.commands["Position"][index] = float(position[index])
            for name, index in zip(WIRE_SLOTS, indices):
                robot.commands["Stiffness"][index] = (args.active_stiffness[name]
                    if hasattr(args, "active_stiffness") else args.stiffness)
        else:
            if not np.array_equal(status, initial_status):
                raise RuntimeError("Leg actuator status changed")
            interval = now - last_time
            # The 20 ms sampling period stays unchanged. Only the single-gap
            # tolerance differs between preparation and active walking.
            preparing = gait_start is None
            stop_s = PREP_STOP_S if preparing else WALK_STOP_S
            dt = round(interval, 9)
            late = dt > IMU_DT
            if not previous_late and IMU_DT < dt < stop_s:
                gap = dict(frame=robot.frames, phase=robot.phase, interval_ms=interval * 1000,
                           processing_ms=(read_start - last_time) * 1000,
                           read_ms=(now - read_start) * 1000, stop_ms=stop_s * 1000)
                if preparing:
                    # Never resample across a gap or reuse a pre-gap validation.
                    gap["action"] = "hold_and_resample"
                    motion_start += interval
                    settle_end += interval
                    sample_start = now
                    tick = 0
                    imu_window.clear()
                    load_window.clear()
                    if sine_check is not None:
                        sine_check.cancel()
                        sine_check = None
                    if not sine:
                        # Do not consume any pre-gap estimator result. A new
                        # calibration window must be complete before initialize().
                        robot.phase = "bc_settle"
                else:
                    # Freeze phase without extending the trial or catching up.
                    # A slow previous target can overlap this same interval.
                    pause = max(0., now - max(last_time, retimed_at))
                    gait_delay += pause
                    gap.update(action="hold_phase", step=step, pause_ms=pause * 1000)
            elif not 0 < dt <= IMU_DT:
                # The receive timestamps include the previous control iteration.
                # Keep diagnostics off disk until the release guard has run.
                limit = stop_s if not previous_late else IMU_DT
                reason = "consecutive delays" if previous_late and late else "feedback interval"
                raise RuntimeError(
                    "Missing or late LoLA feedback at frame {} ({}, {} gait targets sent): "
                    "{:.3f} ms interval ({} limit {:.1f} ms; previous processing and send/log "
                    "{:.3f} ms, next read {:.3f} ms)".format(
                        robot.frames, robot.phase, step, interval * 1000, reason, limit * 1000,
                        (read_start - last_time) * 1000, (now - read_start) * 1000))
            previous_late = late
            if round(now - deadline, 9) >= 0:
                if sine and gait_start is None:
                    raise RuntimeError("Sine start checks did not finish within 5 s after settling")
                if not sine and state is None:
                    raise RuntimeError("BC estimator did not catch up within 5 s after settling")
                break
            if sine and robot.phase == "sine_check_hold" and gait_start is None:
                # Continue sending the phase-zero pose while the worker checks the
                # stationary window. Never block waiting for a worker on a live frame.
                preparation.check_ready(q)
                next_sample = sample_start + (tick // 2 + 1) * DT
                if sine_check is not None and sine_check.done() and now < next_sample:
                    first_target, estimator, check_timing, finished = sine_check.result()
                    if finished <= now and check_timing["velocity_updates"]:
                        if np.any(estimator.sign * loads <= 0):
                            raise ValueError("Both feet must still be loaded at sine start")
                        gait_start = now
                        deadline = now + args.seconds
                        check_timing["hold_ms"] = (now - check_start) * 1000
                        check_timing["velocity_age_ms"] = (now - check_timing["velocity_time"]) * 1000
            elif sine and step == 0:
                commanded = np.asarray(robot.commands["Position"])[indices]
                aligned = preparation.target(now-motion_start, q, loads, commanded)
                if gap is None:
                    robot.phase = preparation.phase
                    for index, value in zip(indices, aligned):
                        robot.commands["Position"][index] = float(value)
            # A tolerated BC walking gap can span two 20 ms sample times.
            # Keep estimator time continuous, even on a frame that holds action.
            while not sine or gait_start is None:
                scheduled = sample_start + (tick + 1) * IMU_DT
                if now < scheduled:
                    break
                fraction = (scheduled - last_time) / (now - last_time)
                imu_window.append(last_imu + fraction * (imu - last_imu))
                tick += 1
                if tick % 2 == 0:
                    q_end = last_q + fraction * (q - last_q)
                    loads_end = last_loads + fraction * (loads - last_loads)
                    load_window.append(loads_end)
                    if sine and sine_check is not None:
                        pair = np.asarray([imu_window[-2], imu_window[-1]])
                        sine_check = startup.submit(_advance_sine_start, sine_check, pair,
                                                    q_end, loads_end, scheduled)
                    elif (gait_start is None and (sine or robot.phase == "bc_settle")
                            and scheduled >= settle_end - 1e-9
                            and len(imu_window) == imu_window.maxlen
                            and len(load_window) == load_window.maxlen):
                        if sine:
                            preparation.check_ready(q_end)
                            robot.phase = "sine_check_hold"
                            check_start = now
                            sine_check = startup.submit(_prepare_sine_start, controller, ready_pose,
                                                        tuple(imu_window), tuple(load_window), q_end, scheduled)
                        else:
                            robot.phase = "bc_estimator_hold"
                            startup.initialize(np.asarray(imu_window), q_end, list(load_window))
                    elif not sine and robot.phase != "bc_settle":
                        pair = np.asarray([imu_window[-2], imu_window[-1]])
                        if state is None:
                            state = startup.ready_before(now)
                        if state is None:
                            startup.advance(pair, q_end, loads_end)
                        else:
                            held_phase = state.phase if gait_start is not None else 0.
                            state.advance(pair[:, 0], pair[:, 1], q_end, loads_end)
                            # Sensor time advances independently of the action clock.
                            state.phase = held_phase
                            if gait_start is None:
                                gait_start = now
                                deadline = gait_start + args.seconds
            if gait_start is not None and gap is None:
                if sine:
                    hold = _tracking_error(tracking, step, last_target, q)
                    if hold is None:
                        due = now
                    else:
                        # Keep the entire command unchanged. The common send below
                        # replies to LoLA without consuming a new phase or sleeping.
                        hold.update(frame=robot.frames, step=step, gait_elapsed_s=now-gait_start)
                        if repeats >= tracking["max_repeats"]:
                            robot.write("sine_tracking_stop", now, repeats=repeats, **hold)
                            raise RuntimeError(
                                "W01 {} error {:.4f} rad after {} repeats at step {}".format(
                                    hold["joint"], hold["error_rad"], repeats, step))
                        repeats += 1
                else:
                    scheduled_target = gait_start + step * DT + gait_delay
                    if now >= scheduled_target and tick // 2 != last_observation_tick:
                        due = scheduled_target
            if due is not None:
                controller_start = time.monotonic()
                phase_time = step * (SINE_DT if sine else DT)
                gait_phase = ((step % cycle_frames) / cycle_frames if cycle_frames
                              else (phase_time * frequency_hz) % 1.)
                step += 1
                if sine:
                    target = first_target if step == 1 else controller(gait_phase)
                    if not np.isfinite(target).all() or np.any(target < lower) or np.any(target > upper):
                        raise ValueError("Sine target outside effective leg limits")
                    decision = dict(gait_phase=gait_phase, sample_time=due, gait_elapsed_s=now-gait_start,
                                    phase_time_s=phase_time)
                    if step == 1:
                        decision["startup"] = check_timing
                else:
                    last_observation_tick = tick // 2
                    state.phase = gait_phase
                    observation = state.observation(executed)
                    action = controller(observation)
                    target, executed = joint_targets(action, lower, upper)
                    decision = dict(observation=observation[0].tolist(), action=action.tolist(),
                                    executed_action=executed.tolist(), gait_elapsed_s=due-gait_start,
                                    gait_phase=gait_phase, sample_time=sample_start + last_observation_tick * DT)
                positions = robot.commands["Position"].copy()
                for index, value in zip(indices, target):
                    positions[index] = float(value)
                target_time = time.monotonic()
                decision["controller_ms"] = (target_time - controller_start) * 1000
                if sine and step == 1:
                    check_timing["handoff_ms"] = (target_time - now) * 1000
                lateness = round(target_time - due, 9)
                if lateness >= WALK_STOP_S:
                    raise RuntimeError(
                        "Walking target {} missed its {:.0f} ms deadline at frame {} "
                        "(feedback {:.1f} ms after schedule, processing {:.1f} ms); target withheld".format(
                            step, WALK_STOP_S * 1000, robot.frames, (now-due)*1000, (target_time-now)*1000))
                if lateness > IMU_DT:
                    # BC retimes its schedule. Sine already waits for fresh feedback.
                    if not sine:
                        gait_delay += lateness
                        retimed_at = target_time
                    decision["target_late_ms"] = lateness * 1000
                robot.commands["Position"] = positions
                robot.phase = "sine_walk" if sine else "bc_walk"
        robot.send()
        if hold is not None:
            robot.write("sine_tracking_hold", now, repeats=repeats, **hold)
        if gap is not None:
            robot.write("sine_feedback_gap" if sine else "bc_feedback_gap", now, **gap)
        if decision is not None:
            if sine:
                last_target = target
                repeats = 0
            robot.write("sine_target" if sine else "bc_decision", time.monotonic(), step=step, frame=robot.frames,
                        computed=target_time, scheduled_s=due-start, target_rad=target.tolist(), **decision)
        last_time, last_imu, last_q, last_loads = now, imu, q, loads
    return step


def _validate_sine_range(amplitudes, limits):
    """Check the entire continuous trajectory before acquiring LoLA."""
    knee = amplitudes["knee_pitch"]
    for joint, center, radius in (
            ("HipRoll", 0., amplitudes["roll"]),
            ("AnkleRoll", 0., amplitudes["roll"]),
            ("KneePitch", .7, knee),
            ("HipPitch", -.35, np.hypot(knee / 2, amplitudes["hip_pitch_cos"])),
            ("AnklePitch", -.35, np.hypot(knee / 2, amplitudes["ankle_pitch_cos"]))):
        for side in ("L", "R"):
            lo, hi = limits[side + joint]
            if center - radius < lo + .001 or center + radius > hi - .001:
                raise ValueError("walk.sine_amplitudes_rad exceeds limits for " + side + joint)


def run_walk(args, limits, recorder):
    if not hasattr(args, "frequency_hz"):
        args.frequency_hz = walk_frequency_hz(args.mode)
    stand_first = getattr(args, "stand_first", False)
    if stand_first:
        import sys
        from Nao import Nao
        from action.stand_and_hold import stand_and_hold
        if not sys.stdin.isatty():
            raise ValueError("--stand-first needs an interactive NAO terminal for the handoff")
    settings = dict(vars(args), slots=LEG_SLOTS, limits_rad=limits, period_s=DT,
                    estimator_period_s=DT, target_period_nominal_s=DT, target_update="estimator",
                    preparation_stop_ms=PREP_STOP_S * 1000, feedback_limit_ms=IMU_DT * 1000,
                    walk_stop_ms=WALK_STOP_S * 1000)
    if args.mode == "sine-walk":
        import sine_expert
        amplitudes = getattr(args, "sine_amplitudes_rad", None)
        if amplitudes is None:
            amplitudes = sine_expert.default_amplitudes()
        _validate_sine_range(amplitudes, limits)
        controller = partial(sine_expert.sine_targets, amplitudes=amplitudes)
        settings.update(controller="sine_expert.sine_targets",
                        sine_amplitudes_rad=amplitudes,
                        target_update="lola_feedback", target_period_nominal_s=SINE_DT,
                        sine_walk_stop_ms=WALK_STOP_S * 1000,
                        standing_velocity="online", startup_timeout_s=STARTUP_TIMEOUT,
                        velocity_estimation="offline",
                        source_sha256=hashlib.sha256(Path(sine_expert.__file__).read_bytes()).hexdigest())
    else:
        import torch
        model_path = ACTOR_PATH
        settings.update(actor_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), command_m_s=[.08, 0.])
        actor = load_actor()
        torch.set_num_threads(1)

        def controller(observation):
            with torch.no_grad():
                return actor(observation)[0].numpy()

        # Complete TorchScript initialization before acquiring the robot socket.
        for _ in range(3):
            sample(controller(torch.zeros(1, 50)), (12,))
    with ExitStack() as stack:
        sine_startup = None
        if args.mode == "sine-walk":
            # Validate the configured pose and start the thread before LoLA.
            # ExitStack runs the release guard before joining the worker.
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            sine_startup = worker, worker.submit(sine_start_pose, controller, amplitudes).result()
        robot = stack.enter_context(guarded_robot(recorder, args.output, settings))
        held_packet = None
        if stand_first:
            stand_and_hold(Nao(robot=robot, handle_sigint=False), handoff=True)
            held_packet = robot.last_packet
        steps = measure_walk(robot, args, controller, limits, held_packet, sine_startup)
        robot.write("test_complete", time.monotonic(), steps=steps)
        print("Completed {} {} targets".format(steps, args.mode))
