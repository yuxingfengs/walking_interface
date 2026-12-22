"""Settings shared by physical NAO experiments and posture actions."""
import json
import math
from itertools import count
from pathlib import Path

from hardware_limits import WALKING_JOINTS


CONFIG = Path(__file__).resolve().with_name("hardware_test_config.json")
LOLA_FRAME_MS = 12
PHYSICAL_JOINTS = set(WALKING_JOINTS) | {"HeadYaw", "HeadPitch"} | {
    side + joint for side in ("L", "R")
    for joint in ("ShoulderPitch", "ShoulderRoll", "ElbowYaw", "ElbowRoll", "WristYaw", "Hand")
}


def validate_sine_cycle_ms(cycle):
    """Require the same integer number of LoLA frames for each footstep."""
    quantum = 2 * LOLA_FRAME_MS
    if type(cycle) is not int or cycle <= quantum or cycle % quantum:
        raise ValueError(
            "walk.sine_cycle_ms must be an integer multiple of {0} ms greater than {0} ms "
            "(e.g. 552 or 1104), got {1!r}".format(quantum, cycle))


def sine_tracking(settings):
    """Validate W01 encoder gating before opening the robot socket."""
    if "sine_tracking" not in settings:
        return None  # Older configs retain the original fixed-frame controller.
    tracking = settings["sine_tracking"]
    if not isinstance(tracking, dict):
        raise ValueError("walk.sine_tracking must be an object")
    if type(tracking.get("startup_only")) is not bool:
        raise ValueError("walk.sine_tracking.startup_only must be true or false")
    threshold = tracking.get("max_error_rad")
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("walk.sine_tracking.max_error_rad must be positive and finite")
    for key in ("startup_frames", "max_repeats"):
        if type(tracking.get(key)) is not int or tracking[key] < 1:
            raise ValueError("walk.sine_tracking.{} must be a positive integer".format(key))
    return tracking.copy()


def load_config():
    with CONFIG.open(encoding="utf-8-sig") as source:
        config = json.load(source)
    walk = config.get("walk", {})
    if not isinstance(walk, dict):
        raise ValueError("walk must be an object")
    if "sine_cycle_ms" in walk:
        validate_sine_cycle_ms(walk["sine_cycle_ms"])
    sine_tracking(walk)
    # Older robot installations kept the FSR unit in the walking section.
    if "fsr_unit" not in config:
        config["fsr_unit"] = walk.get("fsr_unit", "kg")
    if config["fsr_unit"] not in ("kg", "N"):
        raise ValueError("fsr_unit must be kg or N")
    static = config.setdefault("static", {})
    if not isinstance(static, dict):
        raise ValueError("static must be an object")
    seconds = static.setdefault("seconds", 5.0)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("static.seconds must be positive and finite")
    motion = config.setdefault("motion", {})
    if not isinstance(motion, dict) or not isinstance(motion.get("seconds", {}), dict):
        raise ValueError("motion and motion.seconds must be objects")
    # Defaults for recordings and installations predating the motion section.
    durations = motion.setdefault("seconds", {})
    for key, default in (("head_align", 2.), ("sit", 3.), ("sit-stand", 3.),
                         ("expert_crouch", 2.), ("expert_transition", 1.), ("expert_hold", 1.56),
                         ("baseline", 1.), ("step", 4.), ("smooth", 4.), ("sine", 2.), ("return_hold", 1.)):
        value = durations.setdefault(key, default)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError("motion.seconds.{} must be positive and finite".format(key))
    for key, default in (("amplitude", 0.05), ("all_amplitude", 0.035)):
        value = motion.setdefault(key, default)
        if type(value) not in (float, int) or not 0 < value <= 0.05:
            raise ValueError("motion.{} must be in (0, 0.05] rad".format(key))
    repeats = motion.setdefault("repeats", 3)
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("motion.repeats must be a positive integer")
    if motion.setdefault("waveform", "smooth") not in ("step", "smooth", "sine"):
        raise ValueError("motion.waveform must be step, smooth or sine")
    if type(walk.get("stand_first", False)) is not bool:
        raise ValueError("walk.stand_first must be true or false")
    values = config["stiffness"]
    if not isinstance(values, dict) or set(values) != PHYSICAL_JOINTS:
        raise ValueError("stiffness must list all 25 physical joints exactly")
    for name, value in values.items():
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Invalid stiffness for " + name)
    return config


def result_name(settings, key, **fields):
    name = settings[key].format(**fields)
    if not name.strip() or any(c in name for c in '/\\:*?"<>|') or name in (".", ".."):
        raise ValueError("Expected a filename stem for " + key)
    return name


def output_location(args, config):
    mode = args.mode
    if mode in ("static", "imu-axis", "support"):
        group = "static"
    elif mode in ("sine-walk", "bc-walk", "walk-all"):
        group = "walk"
    else:
        group = "motion"
    key = args.action if mode == "motion" else mode
    if mode == "static":
        if args.read_only:
            key = "read-only"
        elif args.relaxed_exchange:
            key = "relaxed-exchange"
    settings = config["outputs"][group]
    name = result_name(settings, key, **vars(args))
    parent = CONFIG.parent / Path(settings["directory"]).expanduser()
    parent.mkdir(parents=True, exist_ok=True)
    for number in count(1):
        run = parent / ("{}_{:02d}".format(name, number))
        try:
            run.mkdir()
        except FileExistsError:
            continue
        if mode in ("walking-joints", "motion-all", "walk-all"):
            return str(run)
        return str(run / (name + ".csv"))
