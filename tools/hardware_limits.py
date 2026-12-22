"""Joint selections and limits for physical NAO tests."""
import json
import math


WALKING_JOINTS = [
    side + joint for side in ("L", "R")
    for joint in ("KneePitch", "AnklePitch", "AnkleRoll", "HipPitch", "HipRoll")
] + ["LHipYawPitch"]
JOINTS = ["HeadYaw"] + WALKING_JOINTS


def walking_limits(path):
    with open(path, encoding="utf-8") as source:
        limits = json.load(source)
    if not isinstance(limits, dict) or set(limits) != set(WALKING_JOINTS):
        raise ValueError("Expected limits for exactly: {}".format(", ".join(WALKING_JOINTS)))
    for joint, pair in limits.items():
        if (not isinstance(pair, list) or len(pair) != 2 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in pair) or
                pair[0] >= pair[1]):
            raise ValueError("Invalid [minimum, maximum] in radians for " + joint)
    return limits
