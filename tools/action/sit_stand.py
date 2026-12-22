"""Rise from the seated pose to the upright pose used on nao31."""
from ._posture import begin, interpolate
from .pose_config import UPRIGHT


def stand(nao, seconds=None):
    """Rise from the seated pose and return with the last command active."""
    duration = seconds["sit-stand"] if seconds is not None else 3.
    return begin(nao) and interpolate(nao, UPRIGHT, duration)
