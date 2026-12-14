"""Independent walk trajectories sharing one PhysX articulation view and one SAC learner."""
import csv
import numpy as np
from basewalk.fixed_cycle import online_stages
from basewalk.phase_fall import PhaseFallBuffer
from basewalk.runner import LOG_FIELDS, training_row
from basewalk.sac import SAC
from batched_environment import PhysicsTrace, ResetDiagnostics, WalkBatch


def initial_agent(cfg, folder):
    agent = SAC(cfg)
    lateral = cfg.get('initialization', {}).get('lateral_start')
    if lateral:
        import torch
        from basewalk.omni_resume import restore_agent
        from basewalk.sac import CONTRACT

        saved = torch.load(folder/'source'/'lateral_start.pth', map_location='cpu', weights_only=True)
        if (saved['kind'] != 'sac_turn_checkpoint_v1' or saved['contract'] != CONTRACT
                or saved['config']['experiment_name'] != lateral['source_experiment']
                or saved['config']['network_inputs'] != cfg['network_inputs']
                or saved['env_steps'] != lateral['env_steps'] or 'recovery' in saved):
            raise ValueError('Expected the numbered 50,000-step walk_lateral SAC checkpoint')
        restore_agent(agent, saved)
    return agent


def check_batch(env, cfg, steps, folder, *, check_all=False):
    """Trial robot 0 by default. Diagnostic callers can explicitly test every robot."""
    agent = initial_agent(cfg, folder)
    samples = falls = 0
    max_hip = 0.
    trials = cfg['isaac']['check_resets']
    hold = cfg['training']['walk_commands']['hold_steps']
    count = env.count if check_all else 1
    print(f'Walking preflight: checking {count} of {env.count} robots '
          f'({trials} trials x {steps} actions per robot)', flush=True)
    paths = [[0] * env.count for _ in range(trials)]
    trial_by_robot = [0] * count
    batch = WalkBatch(env, [hold] * count, folder)
    while min(trial_by_robot) < trials or batch.history or batch.retry_at:
        active = [i for i in sorted(batch.obs) if trial_by_robot[i] < trials]
        ends = []
        for i, prev, nxt, reward, fell, trunc, info, phase in batch.tick(agent, active, False):
            lane = batch.lanes[i]
            np.testing.assert_array_equal(prev[5:8], info['command'])
            np.testing.assert_array_equal(nxt[5:8], lane.command)
            hip = abs(float(lane.q[0] - lane.q[6]))
            # Separate Webots drives share targets but can deflect independently.
            if cfg['isaac'].get('webots_005'):
                pair = env.targets[i, [env.ids[0], env.ids[6]]].detach().cpu().numpy()
                np.testing.assert_allclose(pair, [pair[0]] * 2, atol=1e-6, rtol=0, equal_nan=False)
            elif hip > cfg['isaac']['hip_tolerance_rad']:
                raise ValueError(f'Robot {i} HipYawPitch tracking difference {hip:.4f} rad')
            if not np.isfinite(hip) or not np.isfinite(reward):
                raise ValueError(f'Robot {i} failed physical feedback check')
            max_hip = max(max_hip, hip)
            trial = trial_by_robot[i]
            paths[trial][i] += 1
            samples += 1
            falls += int(fell)
            finished_trial = paths[trial][i] == steps
            if finished_trial:
                trial_by_robot[i] += 1
                if trial_by_robot[i] < trials:
                    clock = (1 + trial_by_robot[i]) * hold
                    lane.persistent_fixed_cycle_stages = online_stages(cfg, {'step': clock, 'robot_index': i})
            if fell or trunc or finished_trial:
                ends.append(i)
        batch.reset(ends)
    return dict(status='simulation_check_passed', num_envs=env.count,
                checked_env_ids=list(range(count)), steps=samples,
                steps_by_robot=paths, falls=falls, max_measured_hip_difference=max_hip,
                optimizer_updates=0, training_started=False)


class OrderedRows:
    def __init__(self, writer, next_step):
        self.writer = writer
        self.next_step = next_step
        self.ready = {}

    def writerow(self, row):
        self.ready[row['step']] = row
        while self.next_step in self.ready:
            self.writer.writerow(self.ready.pop(self.next_step))
            self.next_step += 1


def run_batch(env, cfg, folder, *, resume=None):
    agent = resume['agent'] if resume else initial_agent(cfg, folder)
    state = resume['state'] if resume else {}
    step = state.get('next_step', 1) - 1
    falls = state.get('falls', 0)
    clocks = [0] * env.count
    fixed_steps = cfg['training'].get('fixed_env_steps')
    fixed_counts = [0] * env.count
    next_episode = 1
    if resume:
        with (folder/'training.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                index = int(row['env_id'])
                clocks[index] += 1
                if fixed_steps and int(row['step']) <= fixed_steps:
                    fixed_counts[index] += 1
                next_episode = max(next_episode, int(row['episode']) + 1)
    batch = WalkBatch(env, clocks, folder, mode='train')
    if fixed_steps and step >= fixed_steps:
        for i, lane in enumerate(batch.lanes):
            schedule = lane.persistent_fixed_cycle_stages
            schedule.random_start = fixed_counts[i]
            lane.command = schedule.command(0, 0)
    episodes = list(range(next_episode, next_episode + env.count))
    next_episode += env.count
    train = cfg['training']
    total = train['total_env_steps']
    pending = [PhaseFallBuffer(cfg['reward']['fall_penalty'], cfg) for _ in clocks]
    recovery_step = step
    unpublished = []
    with (folder/'training.csv').open('a' if resume else 'x', newline='') as stream:
        writer = csv.DictWriter(stream, LOG_FIELDS + ['env_id', 'env_step'])
        if not resume:
            writer.writeheader()
        rows = OrderedRows(writer, step + 1)
        while step < total:
            agent.schedule(step + 1)
            warming_up = fixed_steps is not None and step < fixed_steps
            phase_end = min(total, fixed_steps) if warming_up else total
            active = sorted(batch.obs)[:phase_end-step]
            ends = []
            for i, prev, nxt, reward, fell, trunc, info, phase in batch.tick(agent, active, True):
                lane = batch.lanes[i]
                step += 1
                row = training_row(step, episodes[i], reward, fell, trunc, info, lane, agent, phase)
                row.update(env_id=i, env_step=lane.persistent_fixed_cycle_stages.step)
                pending[i].append(prev, info['executed_action'], reward, nxt, fell, {}, row, None)
                if step >= agent.learning_starts and agent.replay.ready(train['batch_size']):
                    metrics = agent.update()
                    row.update({k: metrics[k] for k in ('actor_loss','critic_loss','entropy_coefficient','updates')})
                if fell or trunc or lane.phase < phase:
                    pending[i].flush(agent.replay, rows, fell=fell, complete_cycle=lane.phase < phase)
                falls += int(fell)
                if fell or trunc:
                    ends.append(i)
                    episodes[i] = next_episode
                    next_episode += 1
                if step % train['checkpoint_every'] == 0 or step == total:
                    path = folder/'checkpoints'/f'step_{step:08d}.pth'
                    staged = path.with_suffix('.pending')
                    agent.save(staged, step)
                    unpublished.append((step, staged, path))
                if step - recovery_step >= 500 and (fell or trunc):
                    from basewalk.omni_resume import recovery_state
                    path = folder/'checkpoints'/'recovery_latest.pth'
                    staged = path.with_name(f'recovery_{step}.pending')
                    agent.save(staged, step, recovery=recovery_state(agent))
                    unpublished.append((step, staged, path))
                    recovery_step = step
            for i in batch.interrupted:
                pending[i].flush(agent.replay, rows)
                episodes[i] = next_episode
                next_episode += 1
            if warming_up and step == fixed_steps:
                # Close the fixed-command trajectories before starting the new curriculum phase.
                for i, lane in enumerate(batch.lanes):
                    pending[i].flush(agent.replay, rows)
                    schedule = lane.persistent_fixed_cycle_stages
                    schedule.random_start = schedule.step
                    episodes[i] = next_episode
                    next_episode += 1
                ends = [i for i in range(env.count) if i not in batch.retry_at]
            if step < total:
                batch.reset(ends)
            stream.flush()
            while unpublished and unpublished[0][0] < rows.next_step:
                _, staged, path = unpublished.pop(0)
                staged.replace(path)
        for buffer in pending:
            buffer.flush(agent.replay, rows)
        assert rows.next_step == total + 1
        stream.flush()
        for _, staged, path in unpublished:
            staged.replace(path)
    from basewalk.omni_resume import save_recovery
    save_recovery(agent, folder, total)
    return dict(status='completed', env_steps=total, updates=agent.updates, falls=falls, num_envs=env.count)
