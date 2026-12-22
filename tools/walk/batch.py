"""Prepare independent sine and BC walking trials before opening LoLA."""
from argparse import Namespace
import math
from pathlib import Path

from hardware_config import (LOLA_FRAME_MS, load_config, output_location, result_name,
                             sine_tracking, validate_sine_cycle_ms)
from hardware_limits import WALKING_JOINTS, walking_limits


def walk_frequency_hz(mode, settings=None):
    """Read the sine period or BC frequency before opening LoLA."""
    if settings is None:
        settings = load_config()["walk"]
    frequencies = settings.get("frequency_hz")
    if mode == "sine-walk":
        if ("sine_speed" in settings or "sine_step_ms" in settings or
                (isinstance(frequencies, dict) and mode in frequencies)):
            raise ValueError("Use only walk.sine_cycle_ms for sine timing")
        cycle = settings.get("sine_cycle_ms")
        validate_sine_cycle_ms(cycle)
        return 1000. / cycle
    value = frequencies.get(mode) if isinstance(frequencies, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("walk.frequency_hz.{} must be a positive finite number in hardware_test_config.json".format(mode))
    return value


def plan_walks(args, config):
    suite = args.mode == "walk-all"
    settings = config["walk"]
    modes = ("sine-walk", "bc-walk") if suite else (args.mode,)
    names = config["outputs"]["walk"]
    fields = {"fsr_unit": config["fsr_unit"] if args.fsr_unit is None else args.fsr_unit}
    delay = settings.get("feedback_delay_frames", 4)
    if type(delay) is not int or delay < 1:
        raise ValueError("walk.feedback_delay_frames must be a positive integer")
    fields["feedback_delay_frames"] = delay
    for key in ("accel_signs", "gyro_signs"):
        override = getattr(args, key)
        fields[key] = settings[key] if override is None else override
    if fields["fsr_unit"] not in ("kg", "N"):
        raise ValueError("fsr_unit must be kg or N")
    for key in ("accel_signs", "gyro_signs"):
        signs = fields[key]
        if not isinstance(signs, (list, tuple)) or len(signs) != 3 or any(
                type(v) is not int or v not in (-1, 1) for v in signs):
            raise ValueError("walk.{} requires three signs (-1 or 1)".format(key))

    trials = []
    filenames = []
    for number, mode in enumerate(modes, 1):
        trial = Namespace(**vars(args))
        vars(trial).update(fields)
        trial.mode = mode
        trial.frequency_hz = walk_frequency_hz(mode, settings)
        trial.seconds = args.seconds if args.seconds is not None else settings["seconds"][mode]
        if type(trial.seconds) not in (int, float) or not math.isfinite(trial.seconds) or trial.seconds < 0.04:
            raise ValueError("{} duration must cover at least one 40 ms interval".format(mode))
        trial.stand_first = False
        if mode == "sine-walk":
            from sine_expert import sine_amplitudes
            trial.sine_amplitudes_rad = sine_amplitudes(settings)
            trial.sine_cycle_ms = settings["sine_cycle_ms"]
            trial.sine_step_ms = trial.sine_cycle_ms // 2
            trial.sine_step_frames = trial.sine_step_ms // LOLA_FRAME_MS
            trial.sine_tracking = sine_tracking(settings)
            if "sine_leg_stiffness" in settings and getattr(args, "stiffness", None) is None:
                stiffness = settings["sine_leg_stiffness"]
                if type(stiffness) not in (int, float) or not 0 < stiffness <= 1:
                    raise ValueError("walk.sine_leg_stiffness must be in (0, 1]")
                trial.active_stiffness = dict.fromkeys(WALKING_JOINTS, stiffness)
            trial.stand_first = suite or args.stand_first
            if trial.stand_first is None:
                trial.stand_first = settings.get("stand_first", False)
        if suite:
            stem = result_name(names, mode, **vars(trial))
            filenames.append(result_name(names, "suite-trial", number=number, name=stem) + ".csv")
        trials.append(trial)

    if suite and len(set(name.casefold() for name in filenames)) != len(trials):
        raise ValueError("walk suite filenames must be distinct")
    output = args.output or output_location(args, config)
    if suite:
        directory = Path(output)
        if args.output is not None:
            directory.mkdir(parents=True, exist_ok=False)
        for trial, filename in zip(trials, filenames):
            trial.output = str(directory / filename)
    else:
        trials[0].output = output
    return trials


def run_walk_tests(args, config, recorder, parser):
    from .measure import run_walk

    try:
        limits = walking_limits(args.limits_file)
        trials = plan_walks(args, config)
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError) as error:
        parser.error("walk settings: {}".format(error))
    for trial in trials:
        if trial.mode == "sine-walk":
            print("Sine: {} ms/cycle, {:.4f} Hz, {:g} s".format(
                trial.sine_cycle_ms, trial.frequency_hz, trial.seconds), flush=True)
        if args.mode == "walk-all":
            setup = ("W01: support the robot for the sitting and standing sequence."
                     if trial.stand_first else
                     "W02: support the robot in the symmetric BC start pose "
                     "(both hips/ankles -0.25 rad, knees +0.50 rad).")
            input(setup + " Press Enter when ready (Ctrl+C to stop). ")
        run_walk(trial, limits, recorder)
