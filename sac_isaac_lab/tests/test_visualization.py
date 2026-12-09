"""Regression checks for coordinate frames, live commands, terminal frames and reset."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runner'))
from visualization import playback, select_model
from visualization_scene import heading_vector


class TestVisualization(unittest.TestCase):
    def test_world_axes(self):
        np.testing.assert_allclose(heading_vector(1, 0, math.pi/2), [0, 1], atol=1e-7)
        np.testing.assert_allclose(heading_vector(0, 1, math.pi/2), [-1, 0], atol=1e-7)
        np.testing.assert_allclose(heading_vector(1, 0, -math.pi/2), [0, -1], atol=1e-7)

    def test_checkpoint_selection(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            run = folder/'runs/train_example'
            best = run/'evaluation/20261127/best_actor.pth'
            best.parent.mkdir(parents=True)
            best.touch()
            (run/'effective_config.json').touch()
            (run/'checkpoints').mkdir()
            historical = run/'checkpoints/step_00025000.pth'
            historical.touch()
            (folder/'runs/latest_run.txt').write_text(run.name)
            spec = dict(experiment='walk_lateral', run='latest', checkpoint='best_or_latest')
            with patch('visualization.experiment_directory', return_value=folder):
                self.assertEqual(select_model(spec), (run, best))
                self.assertEqual(select_model(dict(spec, checkpoint=historical.name)), (run, historical))

    def test_edit_then_fall_then_reset(self):
        first = [0.08, 0., 0.]
        second = [0., .04, -.11]

        class Env:
            dt = .04
            sim = Mock()
            yaw = math.pi/2
            def reset(self, command):
                self.command = command
                self.pos = np.array([3., 4., .3])
                self.velocity = np.zeros(3)
                return self._obs()

            def _obs(self):
                return self.command.copy()

            def step(self, action):
                np.testing.assert_array_equal(action, self.command)
                self.pos[1] += .02
                self.velocity = np.array([.5, 0., 0.])
                return self._obs(), 0., True, False, {}

        panel = Mock(reset_requested=False, quit_requested=False)
        panel.command.side_effect = [first, second, second, second]
        def update(step, status, yaw, distance, cmd, body, world):
            if panel.update.call_count == 3:
                panel.reset_requested = True
            if panel.update.call_count == 4:
                panel.quit_requested = True
        panel.update.side_effect = update
        overlay = Mock()
        env = Env()
        playback(Mock(), env, lambda obs: obs, first, panel, overlay)
        frames = [call.args for call in panel.update.call_args_list]
        self.assertEqual([(row[0], row[1]) for row in frames],
                         [(0,'Running'), (1,'Fallen'), (1,'Fallen'), (0,'Running')])
        np.testing.assert_allclose(frames[1][6], [0., .5])
        np.testing.assert_allclose(frames[-1][6], [0., 0.])
        self.assertEqual(frames[-1][3], 0.)
        self.assertEqual(overlay.reset.call_count, 2)
        self.assertEqual(env.sim.render.call_count, 4)
