"""Head alignment and the original Berlin United seated pose."""
from ._posture import begin, interpolate
from .pose_config import HEAD_NEUTRAL, SEATED


def sit(nao, seconds=None):
    """Align the head, then interpolate to the seated pose."""
    head_time = seconds["head_align"] if seconds is not None else 2.
    sit_time = seconds["sit"] if seconds is not None else 3.
    return (begin(nao)
            and interpolate(nao, HEAD_NEUTRAL, head_time)
            and interpolate(nao, SEATED, sit_time))
