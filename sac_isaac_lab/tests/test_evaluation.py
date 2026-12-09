import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runner'))
from evaluation import compare, trial


class TestEvaluation(unittest.TestCase):
    def test_warmup_and_fall(self):
        class Env:
            def reset(self, command):
                self.step_count = 0
                return np.zeros(1)

            def step(self, action):
                self.step_count += 1
                velocity = np.array([9 if self.step_count == 1 else 3, 4, 0])
                return np.zeros(1), 0, self.step_count == fall_step, False, dict(actual_velocity=velocity)

        env = Env()
        fall_step = 0
        result = trial(env, lambda obs: obs, [0, 0, 0], 3, 1)
        self.assertEqual(result['error_m_s'], 5)
        fall_step = 1
        result = trial(env, lambda obs: obs, [0, 0, 0], 3, 1)
        self.assertEqual((result['status'], result['steps']), ('fell', 1))

    def test_shortlist_and_no_winner(self):
        pool = [dict(step=i, checkpoint=str(i)) for i in range(11)]
        report = dict(screen_commands=[0]*3, commands=[1]*10, results=[], screening=[])
        def assess(env, candidate, commands, steps, warmup):
            completed = (3 if candidate['step'] else 2) if steps == 100 else 9
            return dict(candidate, completed=completed, mean_error_m_s=candidate['step'])

        with patch('evaluation.assess', assess):
            self.assertIsNone(compare(None, pool, report))
        self.assertEqual(len(report['screening']), 11)
        self.assertEqual([r['step'] for r in report['results']], list(range(1, 11)))
