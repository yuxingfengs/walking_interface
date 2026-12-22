"""Sensor-to-Actor interface for experiment 005's fixed forward Walk evaluation."""
from pathlib import Path

import numpy as np

if __package__:
    from .sensors.contact_velocity import ContactVelocity
    from .sensors.nao_inertial_velocity import InertialVelocity
else:
    from sensors.contact_velocity import ContactVelocity
    from sensors.nao_inertial_velocity import InertialVelocity


ACTOR_PATH = Path(__file__).with_name("actor.pt")
DEFAULT_POSE = np.array([0., 0., -.25, .5, -.25, 0.] * 2, np.float32)
CONTACT = dict(min_load_n=3., load_ramp_n=10., sole_roll_rate_rad_s=1.,
               slip_residual_m_s=.15, disagreement_m_s=.06, correction_time_s=.08)
DT = .04


def sample(value, shape):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'Expected finite sensor data of shape {shape}')
    return value


def load_actor():
    import torch
    return torch.jit.load(str(ACTOR_PATH), map_location='cpu').eval()


def standing_load_sign(loads):
    median = np.median(loads, axis=0)
    if np.any(np.abs(median) < 1e-6):
        raise ValueError('Both feet must be loaded at reset')
    return np.sign(median)


class ForwardWalkInput:
    """Create a fresh instance at reset, after both feet have settled."""
    def __init__(self, stationary_accel, stationary_gyro, joint_angles, settled_loads):
        self.imu = InertialVelocity(stationary_accel, stationary_gyro)
        self.q = sample(joint_angles, (12,)).astype(np.float32)
        self.qdot = np.zeros(12, np.float32)
        loads = sample(settled_loads, (16, 2))
        self.sign = standing_load_sign(loads)
        self.loads = np.maximum(0., loads[-1] * self.sign)
        self.contact = ContactVelocity(CONTACT, self.q, self.imu.rotation, self.loads)
        self.body_velocity = np.zeros(3)
        self.phase = 0.

    def advance(self, acceleration, gyro, joint_angles, foot_loads):
        """Two consecutive 20 ms IMU samples and one end-of-interval encoder/FSR sample."""
        acceleration = sample(acceleration, (2, 3))
        gyro = sample(gyro, (2, 3))
        q = sample(joint_angles, (12,)).astype(np.float32)
        loads = np.maximum(0., sample(foot_loads, (2,)) * self.sign)
        before = self.imu.torso_displacement
        for a, w in zip(acceleration, gyro):
            self.imu.advance(a, w, DT / 2)
        v_imu = self.imu.rotation.T @ (self.imu.torso_displacement - before) / DT
        self.body_velocity = self.contact.advance(q, self.imu.rotation, loads, v_imu, DT)
        self.loads += .3 * (loads - self.loads)
        self.qdot = (q - self.q) / DT
        self.q = q
        self.phase = (self.phase + DT * .6366197723675814) % 1.

    def observation(self, previous_executed, vx_cmd=.08, vy_cmd=0.):
        """Pack the 50 network inputs for Walk with wz_cmd=0."""
        import torch
        prev = sample(previous_executed, (12,))
        commands = sample([vx_cmd, vy_cmd], (2,))
        if abs(prev[0] - prev[6]) > 1e-7:
            raise ValueError('Previous HipYawPitch actions must agree')
        phase = 2 * np.pi * self.phase
        support = (self.loads[0] - self.loads[1]) / (self.loads.sum() + 1e-6)
        state = np.r_[self.imu.projected_gravity, self.imu.last_rate[:2], commands[0], 0.,
                      np.cos(phase), np.sin(phase), self.q - DEFAULT_POSE, .1 * self.qdot,
                      prev[:6], prev[7:], self.body_velocity[:2], support,
                      self.imu.last_rate[2], 0., commands[1]]
        return torch.from_numpy(state.astype(np.float32)).unsqueeze(0)


def joint_targets(action, lower, upper):
    """Use 005 effective limits in radians and return both targets and executed feedback."""
    a = np.clip(sample(action, (12,)).astype(np.float32), -1., 1.)
    lo = sample(lower, (12,)).astype(np.float32)
    hi = sample(upper, (12,)).astype(np.float32)
    hip_lo, hip_hi = max(lo[0], lo[6]), min(hi[0], hi[6])
    if np.any(lo >= hi) or hip_lo > hip_hi:
        raise ValueError('Invalid effective joint limits')
    a[0] = a[6] = .5 * (a[0] + a[6])
    target = np.clip(DEFAULT_POSE + .4 * a, lo, hi)
    target[0] = target[6] = np.clip(.5 * (target[0] + target[6]), hip_lo, hip_hi)
    return target, (target - DEFAULT_POSE) / .4
