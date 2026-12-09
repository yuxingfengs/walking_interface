import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runner'))
from nao_inertial_velocity import InertialVelocity, SENSOR_POSITION, rotation_increment


class InertialVelocityTests(unittest.TestCase):
    def test_acceleration_in_tilted_torso(self):
        rotation = rotation_increment(np.array([0., .18, 0.]))
        mount = np.array([1., -1., -1.])
        g = np.array([0., 0., 9.81])
        bias = np.array([.002, -.003, .001])
        at_rest = (rotation.T @ g) * mount
        imu = InertialVelocity([at_rest] * 50, [bias] * 50)
        for _ in range(100):
            imu.advance(at_rest, bias, .01)
        np.testing.assert_allclose(imu.torso_displacement, 0., atol=1e-10)
        moving = rotation.T @ (g + [.25, -.1, 0.]) * mount
        for _ in range(100):
            imu.advance(moving, bias, .01)
        np.testing.assert_allclose(imu.velocity, [.25, -.1, 0.], atol=.002)

    def test_rotation_about_stationary_torso_origin(self):
        g = np.array([0., 0., 9.81])
        mount = np.array([1., -1., -1.])
        imu = InertialVelocity([g * mount] * 50, np.zeros((50, 3)))
        dt = .005
        for step in range(1, 201):
            t = step * dt
            pitch = .25 * (1. - math.cos(2 * math.pi * t))
            rate = np.array([0., .5 * math.pi * math.sin(2 * math.pi * t), 0.])
            alpha = np.array([0., math.pi ** 2 * math.cos(2 * math.pi * t), 0.])
            rotation = rotation_increment(np.array([0., pitch, 0.]))
            offset_accel = np.cross(alpha, SENSOR_POSITION) + np.cross(rate, np.cross(rate, SENSOR_POSITION))
            imu.advance((rotation.T @ g + offset_accel) * mount, rate, dt)
            np.testing.assert_allclose(imu.torso_displacement, 0., atol=.0015)

    def test_placeholder_acceleration_invalidates_calibration(self):
        with self.assertRaises(ValueError):
            InertialVelocity(np.zeros((50, 3)), np.zeros((50, 3)))


if __name__ == '__main__':
    unittest.main()
