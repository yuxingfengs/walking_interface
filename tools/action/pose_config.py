"""Static NAO joint targets in radians. Omitted joints keep their current target."""
from math import radians


HEAD_NEUTRAL = {"HeadYaw": 0., "HeadPitch": 0.}

# Upright stance measured on nao31. LHipYawPitch drives both hips.
UPRIGHT = {
    **HEAD_NEUTRAL,
    "LHipYawPitch": 0.,
    "LShoulderPitch": radians(90.), "RShoulderPitch": radians(90.),
    "LShoulderRoll": radians(5.), "RShoulderRoll": radians(-5.),
    "LHipRoll": 0., "RHipRoll": 0.,
    "LHipPitch": radians(-5.), "RHipPitch": radians(-5.),
    "LKneePitch": radians(10.), "RKneePitch": radians(10.),
    "LAnklePitch": radians(-5.), "RAnklePitch": radians(-5.),
    "LAnkleRoll": 0., "RAnkleRoll": 0.,
}

# Berlin United seated pose; the head is aligned in the preceding action phase.
SEATED = {
    "LHipYawPitch": 0.,
    "LShoulderPitch": 0., "RShoulderPitch": 0.,
    "LShoulderRoll": 0., "RShoulderRoll": 0.,
    "LHipRoll": 0., "RHipRoll": 0.,
    "LHipPitch": radians(-52.89), "RHipPitch": radians(-53.50),
    "LKneePitch": radians(121.04), "RKneePitch": radians(121.47),
    "LAnklePitch": radians(-68.15), "RAnklePitch": radians(-67.97),
    "LAnkleRoll": 0., "RAnkleRoll": 0.,
}


def sine_expert_start(amplitudes=None):
    """Phase zero has zero roll and the knees at their midpoint."""
    if amplitudes is None:
        if __package__ == "tools.action":
            from ..sine_expert import default_amplitudes
        else:
            from sine_expert import default_amplitudes
        amplitudes = default_amplitudes()
    hip = amplitudes["hip_pitch_cos"]
    ankle = amplitudes["ankle_pitch_cos"]
    return {
        "LHipYawPitch": 0.,
        "LHipRoll": 0., "RHipRoll": 0.,
        "LHipPitch": -.35 + hip, "RHipPitch": -.35 - hip,
        "LKneePitch": .70, "RKneePitch": .70,
        "LAnklePitch": -.35 - ankle, "RAnklePitch": -.35 + ankle,
        "LAnkleRoll": 0., "RAnkleRoll": 0.,
    }


def __getattr__(name):
    if name == "SINE_EXPERT_START":
        return sine_expert_start()
    raise AttributeError(name)
