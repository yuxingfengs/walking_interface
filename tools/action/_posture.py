"""Position interpolation on a caller-owned Nao connection."""
from .helper_function.interpolate import clamped_progress
from hardware_config import load_config


def begin(nao):
    if not nao.initialized:
        nao.jointMotorData.update(nao.jointSensorData)
        # Nao's first update acknowledges its initial sensor read without sending.
        if not nao.update():
            return False
        stiffness = getattr(nao.robot, "posture_stiffness", None)
        if stiffness is None:
            stiffness = load_config()["stiffness"]
        nao.jointStiffnessData.update(stiffness)
    return nao.running


def interpolate(nao, angles, duration):
    starts = {name: nao.jointMotorData[name] for name in angles}
    start = nao.getTime()
    while True:
        u = max(0., min(1., (nao.getTime() - start) / duration))
        weight = clamped_progress(u)
        for name, target in angles.items():
            nao.jointMotorData[name] = starts[name] + weight * (target - starts[name])
        if not nao.update():
            return False
        if u == 1.:
            return True
