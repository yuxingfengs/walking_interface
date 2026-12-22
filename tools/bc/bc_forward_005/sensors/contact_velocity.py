"""Correct interval-average IMU torso velocity using stationary sole contacts."""
import numpy as np

from .footstep_ik import forward


class ContactVelocity:
    def __init__(self, config, q, rotation, loads):
        self.cfg = config
        if any(not np.isfinite(value) or value <= 0 for value in config.values()):
            raise ValueError('Contact velocity settings must be finite and positive')
        self.offset = np.zeros(3)  # velocity correction in the inertial reference frame
        self.weights = np.zeros(2)
        self.positions, self.normals = self._soles(q, rotation)
        self.loads = loads.copy()

    @staticmethod
    def _soles(q, rotation):
        poses = forward(q)
        return poses[:, :3, 3] @ rotation.T, poses[:, :3, 2] @ rotation.T

    def advance(self, q, rotation, loads, imu_body_velocity, dt):
        positions, normals = self._soles(q, rotation)
        # A fixed contact has zero world velocity. Its torso-relative motion
        # therefore gives an independent estimate of torso-origin velocity.
        feet_velocity = (self.positions - positions) / dt
        normal_rate = np.linalg.norm(normals - self.normals, axis=1) / dt
        stable_load = np.minimum(self.loads, loads)
        confidence = np.clip((stable_load - self.cfg['min_load_n']) /
                             self.cfg['load_ramp_n'], 0., 1.)
        confidence /= 1. + (normal_rate / self.cfg['sole_roll_rate_rad_s']) ** 2
        prediction = rotation @ imu_body_velocity + self.offset
        residual = feet_velocity - prediction
        confidence /= 1. + np.linalg.norm(residual, axis=1) / self.cfg['slip_residual_m_s']
        # Disagreement matters most when both contacts would carry equal weight.
        peak = confidence.max()
        if peak > 0.:
            balance = confidence.min() / peak
            difference = np.linalg.norm(feet_velocity[0] - feet_velocity[1])
            gain = -np.expm1(-dt / self.cfg['correction_time_s'])
            gain *= peak / (1. + (balance * difference / self.cfg['disagreement_m_s']) ** 2)
            self.weights = gain * confidence / confidence.sum()
        else:
            self.weights = np.zeros(2)
        correction = self.weights @ residual
        self.offset += correction
        self.positions, self.normals, self.loads = positions, normals, loads.copy()
        return rotation.T @ (prediction + correction)
