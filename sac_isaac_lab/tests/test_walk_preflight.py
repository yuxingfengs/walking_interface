"""Check independent trial admission without starting Kit."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class PreflightTests(unittest.TestCase):
    def test_ready_robot_starts_next_trial_while_peer_recovers(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('walk_preflight', root/'runner/walk_batch.py')
        runner = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', [str(root/'training'), *sys.path]), \
                patch.dict(sys.modules, batched_environment=Mock()):
            spec.loader.exec_module(runner)

        # Robot 1 starts earlier. Robot 0 falls on its first action.
        available = [[1], [1], [0], [1], [0, 1], [0, 1], [0, 1]]
        expected = [[1], [1], [0], [1], [0, 1], [0], [0]]
        obs = np.zeros(8)
        lanes = [SimpleNamespace(q=np.zeros(12), command=obs[5:8]) for _ in range(2)]
        batch = Mock(lanes=lanes, obs=available[0], history={}, retry_at={})
        calls = []

        def tick(agent, active, explore):
            t = len(calls)
            self.assertEqual(active, expected[t])
            calls.append(active)
            batch.obs = available[min(t + 1, len(available) - 1)]
            return [(i, obs, obs, 0., t == 2, False, {'command': obs[5:8]}, 0.) for i in active]

        batch.tick.side_effect = tick
        cfg = dict(isaac=dict(check_resets=2, hip_tolerance_rad=.1),
                   training=dict(walk_commands=dict(hold_steps=100)))
        with patch.object(runner, 'SAC'), patch.object(runner, 'WalkBatch', return_value=batch), \
                patch.object(runner, 'online_stages') as schedule:
            result = runner.check_batch(SimpleNamespace(count=2), cfg, 2, None)
        self.assertEqual(result['steps_by_robot'], [[2, 2], [2, 2]])
        self.assertEqual(result['falls'], 1)
        self.assertEqual([call.args[1] for call in schedule.call_args_list],
                         [dict(step=200, robot_index=1), dict(step=200, robot_index=0)])
        self.assertEqual([c.args[0] for c in batch.reset.call_args_list],
                         [[], [1], [0], [], [0, 1], [], [0]])
