"""Exercise walking preflight and reset scope without starting Kit."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_module(path, imports):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, 'path', [str(ROOT/'training'), *sys.path]), patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    return module


class PreflightTests(unittest.TestCase):
    def test_one_robot_in_single_and_parallel_scenes(self):
        physics = load_module(ROOT.parent/'environments/isaac_lab/batched_environment.py', {
            'isaaclab.utils.math': SimpleNamespace(quat_apply_inverse=lambda q, v: v),
            'environment': SimpleNamespace(host=lambda x: x.numpy()),
        })
        runner = load_module(ROOT/'runner/walk_batch.py', {'batched_environment': physics})
        cfg = dict(isaac=dict(check_resets=2, hip_tolerance_rad=.1), support_observation={},
                   training=dict(walk_commands=dict(hold_steps=100)))
        obs = np.zeros(8)
        schedule = Mock()
        schedule.command.return_value = obs[5:8]
        agent = Mock()
        agent.act_batch.return_value = np.zeros((1, 10))
        for count in (1, 32):
            with self.subTest(count=count):
                xyz = torch.zeros(count, 3)
                q = torch.zeros(count, 12)
                if count == 32:
                    cfg['isaac']['webots_005'] = {'self_collisions': False}
                    q[0, 6] = .12  # Independent measured angles, identical targets.
                data = SimpleNamespace(default_root_state=xyz, root_link_pos_w=xyz,
                                       root_link_quat_w=torch.zeros(count, 4), projected_gravity_b=xyz,
                                       root_ang_vel_b=xyz, joint_pos=q, joint_vel=q)
                forces = torch.zeros(count, 2, 3)
                forces[1:] = float('nan')  # Unchecked robots must not enter the retry queue.
                writes = []
                env = SimpleNamespace(
                    count=count, cfg=cfg, imu=None, settings=cfg['isaac'], sim=SimpleNamespace(device='cpu'),
                    robot=SimpleNamespace(data=data), scene=SimpleNamespace(env_origins=xyz),
                    env=dict(settle_steps=1, action_scale=1.), dt=.02,
                    reset_clearance_m=.01, reset_release_offset_m=0., yaw_filter=Mock(),
                    targets=q.clone(), ids=list(range(12)), lower=None, upper=None,
                    write_reset_pose=lambda ids, offset: writes.append(ids.tolist()),
                    _advance_physics=lambda trace: forces, _fell=lambda: False, _obs=lambda: obs,
                    finish_step=lambda *args: (obs, 0., False, False, {'command': obs[5:8]}))
                agent.reset_mock()
                with patch.multiple(physics, ResetDiagnostics=Mock(), SupportObservation=Mock(),
                                    online_stages=Mock(return_value=schedule),
                                    joint_targets=lambda *args: (np.zeros(12), np.zeros(10))), \
                        patch.object(runner, 'initial_agent', return_value=agent), \
                        patch.object(runner, 'online_stages', return_value=schedule):
                    result = runner.check_batch(env, cfg, 200, None)
                    self.assertEqual(result['num_envs'], count)
                    self.assertEqual(result['checked_env_ids'], [0])
                    self.assertEqual(result['steps_by_robot'], [[200] + [0]*(count-1)] * 2)
                    self.assertEqual(result['steps'], 400)
                    if count == 32:
                        self.assertAlmostEqual(result['max_measured_hip_difference'], .12)
                    self.assertEqual(agent.act_batch.call_count, 400)
                    agent.update.assert_not_called()
                    self.assertTrue(writes and all(ids == [0] for ids in writes))
                    batch = physics.WalkBatch(env, [0]*count, None, mode='train')
                    self.assertEqual(writes[-1], list(range(count)))
                    self.assertEqual(sorted(batch.history), list(range(count)))

    def test_ready_robot_starts_next_trial_while_peer_recovers(self):
        runner = load_module(ROOT/'runner/walk_batch.py', {'batched_environment': Mock()})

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
            result = runner.check_batch(SimpleNamespace(count=2), cfg, 2, None, check_all=True)
        self.assertEqual(result['steps_by_robot'], [[2, 2], [2, 2]])
        self.assertEqual(result['falls'], 1)
        self.assertEqual([call.args[1] for call in schedule.call_args_list],
                         [dict(step=200, robot_index=1), dict(step=200, robot_index=0)])
        self.assertEqual([c.args[0] for c in batch.reset.call_args_list],
                         [[], [1], [0], [], [0, 1], [], [0]])
