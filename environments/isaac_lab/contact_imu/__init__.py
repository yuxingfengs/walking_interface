"""Adapt the Webots 005 estimator to body-aligned Isaac Lab IMU samples."""
from collections import deque

import numpy as np

from .contact_velocity import ContactVelocity
from .nao_inertial_velocity import InertialVelocity, SENSOR_POSITION


def average_imu_samples(samples, window):
    """Reduce consecutive physics ticks per robot, preserving the six body axes."""
    if window < 1 or samples.ndim != 3 or samples.shape[-1] != 6 or len(samples) % window:
        raise ValueError('Expected complete IMU windows of shape (ticks, robots, 6)')
    return samples.reshape(-1, window, *samples.shape[1:]).mean(axis=1)


class PlanarVelocity:
    def __init__(self, cfg):
        self.cfg = cfg
        self.period = cfg['sample_period_s']
        self.window = deque(maxlen=round(cfg['calibration_window_s'] / self.period))

    def calibrate(self, q, loads):
        samples = np.asarray(self.window)
        if len(samples) != self.window.maxlen:
            raise ValueError('Incomplete settling window for the simulated IMU')
        # The reused Webots estimator expects accelerometer axes rotated by Rx(pi).
        self.imu = InertialVelocity(samples[:, :3] * [1., -1., -1.], samples[:, 3:],
                                    subtract_gyro_bias=self.cfg.get('subtract_gyro_bias', True))
        self.contact = ContactVelocity(self.cfg['contact'], q, self.imu.rotation, loads)
        return np.zeros(2, dtype=np.float32)

    def advance(self, samples, q, loads):
        if not np.isfinite(samples).all():
            raise ValueError('Nonfinite simulated IMU reading')
        before = self.imu.torso_displacement
        for sample in samples:
            self.imu.advance(sample[:3] * [1., -1., -1.], sample[3:], self.period)
        dt = len(samples) * self.period
        rotation = self.imu.rotation
        velocity = rotation.T @ (self.imu.torso_displacement - before) / dt
        return self.contact.advance(q, rotation, loads, velocity, dt)[:2]
