import json
from pathlib import Path
import sys
import unittest

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
from contact_imu import PlanarVelocity, average_imu_samples


class ContactImuTests(unittest.TestCase):
    def setUp(self):
        project = json.loads((SIM.parents[1] / 'sac_isaac_lab/config.json').read_text())
        cfg = project['walking']['task']['environment']['planar_velocity_estimator']
        self.q = np.zeros(12)
        self.sample = np.array([0., 0., 9.81, 0., 0., 0.])
        self.est = PlanarVelocity(cfg)
        self.est.window.extend([self.sample] * 25)
        self.loads = np.array([25., 25.])
        self.est.calibrate(self.q, self.loads)

    def test_gyro_mean_is_diagnostic_only_for_new_isaac_walks(self):
        sample = self.sample.copy()
        sample[3:] = [.02756, .01764, -.00802]
        legacy = self.est.cfg.copy()
        self.assertIs(legacy.pop('subtract_gyro_bias'), False)
        for estimator, expected in ((self.est, sample[3:]), (PlanarVelocity(legacy), np.zeros(3))):
            estimator.window.extend([sample] * estimator.window.maxlen)
            estimator.calibrate(self.q, self.loads)
            np.testing.assert_allclose(estimator.imu.stationary_gyro_mean, sample[3:])
            np.testing.assert_allclose(estimator.imu.last_rate, expected, atol=1e-10)
            estimator.advance([sample, sample], self.q, self.loads)
            np.testing.assert_allclose(estimator.imu.last_rate, expected, atol=1e-10)

    def test_motion_still_rejected_when_bias_subtraction_disabled(self):
        sample = self.sample.copy()
        sample[3] = .2
        self.est.window.extend([sample] * self.est.window.maxlen)
        with self.assertRaisesRegex(ValueError, 'stand still'):
            self.est.calibrate(self.q, self.loads)

    def test_physics_windows_preserve_robots_axes_and_action_time(self):
        samples = np.arange(10 * 3 * 6, dtype=np.float32).reshape(10, 3, 6)
        reduced = average_imu_samples(samples, 5)
        np.testing.assert_array_equal(reduced, samples[[2, 7]])
        self.assertTrue(self.est.cfg['average_physics_samples'])
        self.assertAlmostEqual(len(reduced) * self.est.period, .040)
        with self.assertRaises(ValueError):
            average_imu_samples(samples[:-1], 5)

    def test_stationary_body_and_loaded_feet(self):
        vel = self.est.advance([self.sample, self.sample], self.q, self.loads)
        np.testing.assert_allclose(vel, 0., atol=1e-8)
        self.assertTrue(np.all(self.est.contact.weights > 0.))

    def test_unloaded_feet_allow_inertial_motion_and_touchdown_corrects_it(self):
        moving = self.sample.copy()
        moving[:2] = [1., -0.5]
        for _ in range(10):
            vel = self.est.advance([moving, moving], self.q, np.zeros(2))
        self.assertGreater(vel[0], 0.3)
        self.assertLess(vel[1], -0.15)
        np.testing.assert_array_equal(self.est.contact.weights, 0.)
        for _ in range(80):
            corrected = self.est.advance([self.sample, self.sample], self.q, self.loads)
        self.assertLess(np.linalg.norm(corrected), .02)

    def test_single_loaded_leg_uses_encoder_motion(self):
        q = self.q.copy()
        q[2] += .04
        vel = self.est.advance([self.sample, self.sample], q, np.array([30., 0.]))
        self.assertGreater(abs(vel[0]), 1.e-3)
        self.assertEqual(self.est.contact.weights[1], 0.)
