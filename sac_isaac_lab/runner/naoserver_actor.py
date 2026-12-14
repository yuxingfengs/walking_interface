"""Play a saved walking Actor through the Berlin United Webots NaoServer."""
import argparse
import csv
import json
import math
import socket
import struct
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
try:
    import msgpack
except ImportError:
    from pip._vendor import msgpack  # Offline fallback for the project's Webots conda env.

from nao_inertial_velocity import InertialVelocity
from run_storage import selected_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (ROOT / 'experiments/training_trials/walk_lateral/runs'
               / 'config_160698eeda46051d/train_20261210T105808Z_0dad3c65')
WIRE = ('HeadYaw HeadPitch LShoulderPitch LShoulderRoll LElbowYaw LElbowRoll LWristYaw '
        'LHipYawPitch LHipRoll LHipPitch LKneePitch LAnklePitch LAnkleRoll RHipRoll '
        'RHipPitch RKneePitch RAnklePitch RAnkleRoll RShoulderPitch RShoulderRoll '
        'RElbowYaw RElbowRoll RWristYaw LHand RHand').split()


def send(sock, value):
    data = msgpack.packb(value, use_bin_type=True)
    sock.sendall(struct.pack('!I', len(data)) + data)


def read_exact(sock, size):
    result = bytearray()
    while len(result) < size:
        chunk = sock.recv(size - len(result))
        if not chunk:
            raise EOFError('NaoServer disconnected')
        result.extend(chunk)
    return result


def receive(sock):
    size, = struct.unpack('!I', read_exact(sock, 4))
    if not 0 < size <= 1024 * 1024:
        raise ValueError(f'Unexpected message size {size}')
    return msgpack.unpackb(read_exact(sock, size), raw=False)


def values(data, key, sizes):
    a = np.asarray(data[key], dtype=float)
    if a.ndim != 1 or len(a) not in sizes or not np.isfinite(a).all():
        raise ValueError(f'Invalid sensor {key}: {a}')
    return a


class WalkingActor:
    def __init__(self, run, checkpoint, command):
        payload = torch.load(run / 'checkpoints' / checkpoint, map_location='cpu', weights_only=True)
        cfg = payload.get('config')
        if cfg is None:
            cfg = json.loads((run / 'effective_config.json').read_text(encoding='utf-8-sig'))
        source = run / 'source'
        if not (source / 'basewalk/sac.py').is_file():
            source = ROOT / 'training'
        sys.path.insert(0, str(source))
        from basewalk import core
        from basewalk.sac import SquashedGaussianActor
        from basewalk.reward_velocity import RewardVelocity
        from basewalk.support_observation import SupportObservation
        if (cfg['actor_observation'] != 'shared_state_with_yaw_ema_only_v1' or
                cfg['network_inputs'] != 'compact_planar_command_coupled_v1'):
            raise ValueError('Unsupported Actor observation contract')
        self.actor = SquashedGaussianActor(cfg, payload['sac_spec']).eval()
        self.actor.load_state_dict(payload['actor'], strict=True)
        self.core = core
        self.env = cfg['environment']
        self.dt = cfg['isaac']['physics_dt'] * cfg['isaac']['decimation']
        self.command = core.vector(command, 3, 'command')
        bounds = np.asarray(self.env['command_ranges'])
        if np.any((command < bounds[:, 0]) | (command > bounds[:, 1])):
            raise ValueError('Command exceeds training range')
        self.phase = self.env.get('initial_gait_phase', 0.)
        self.last = np.zeros(12)
        self.old_q = None
        self.support_type = SupportObservation
        self.support_cfg = cfg['support_observation']
        tau = cfg['reward']['biped_tracking']['turn_yaw_lowpass_tau_s']
        self.yaw_filter = RewardVelocity('command_ema', -math.expm1(-self.dt / tau),
                                         continuous_turn=any(k in cfg['training'] for k in ('yaw_ramp', 'omni_curriculum')))
        self.settle = self.env['settle_steps'] * self.dt
        self.stand = np.array([cfg['isaac']['standing_joint_positions'][j] for j in WIRE])
        self.indices = [WIRE.index('LHipYawPitch' if j == 'RHipYawPitch' else j) for j in core.JOINTS]
        self.lower = core.MINIMUM + self.env['joint_margin']
        self.upper = core.MAXIMUM - self.env['joint_margin']
        self.target = self.stand.copy()
        self.raw = np.zeros(12)
        print(f'{checkpoint}: step {payload.get("env_steps")}, policy period {self.dt:.3f} s', flush=True)

    @torch.inference_mode()
    def update(self, q, gravity, gyro, velocity, support, interval):
        first = self.old_q is None
        qvel = np.zeros(12) if first else (q - self.old_q) / interval
        self.old_q = q.copy()
        if not first:
            self.phase = (self.phase + interval * self.env['gait_frequency_hz']) % 1.
            if np.linalg.norm(self.command[:2]) <= 1e-8:
                self.yaw_filter.advance(np.r_[velocity[:2], gyro[2]], self.command, 0)
        valid = self.yaw_filter.value is not None
        scale = self.env['yaw_rate_scale']
        base = self.core.observation(gravity, gyro[:2], self.command, self.phase, q, qvel,
                                     self.last, self.env, yaw_rate=gyro[2], body_velocity=velocity[:2],
                                     support_load_difference=support)
        obs = np.r_[base, gyro[2]*scale, self.yaw_filter.value[2]*scale if valid else 0.,
                    float(valid), 0., 0.].astype(np.float32)
        self.raw = self.actor(torch.from_numpy(obs)[None])[0].numpy()
        angles, self.last = self.core.joint_targets(self.raw, self.env['action_scale'],
                                                    self.lower, self.upper)
        self.target[self.indices] = angles


def run_episode(sock, actor, seconds, log):
    joints = actor.core.JOINTS
    fields = ['time_s', 'policy_step', 'phase', 'cmd_vx', 'cmd_vy', 'cmd_wz',
              'imu_vx', 'imu_vy', 'gps_vx', 'gps_vy', 'support', 'gravity_z']
    writer = csv.writer(log)
    writer.writerow(fields + [f'{prefix}_{j}' for prefix in ('action', 'target_rad', 'measured_rad') for j in joints])
    send(sock, 'Hello World')
    imu = None
    previous_time = start = last_policy = active = None
    previous_gps = previous_displacement = None
    imu_window, load_window = deque(), deque(maxlen=16)
    policy_steps = 0
    while True:
        frame = receive(sock)
        t = float(frame['Time'])
        interval = 0. if previous_time is None else t - previous_time
        if not math.isfinite(t) or (previous_time is not None and not 0 < interval <= actor.dt + 1e-7):
            raise ValueError(f'Invalid simulation time interval {interval}')
        previous_time = t
        if start is None:
            start = t
        s = frame['lolaSensors']
        accel = values(s, 'Accelerometer', [3])
        gyro = values(s, 'Gyroscope', [3])
        q = values(s, 'Position', [23, 25])[actor.indices]
        fsr = values(s, 'FSR', [8])
        forces = np.zeros((2, 3))
        forces[:, 2] = fsr[[0, 4]]
        if imu is None:
            imu_window.append((t, accel, gyro))
            while imu_window and imu_window[0][0] < t - .5:
                imu_window.popleft()
            load_window.append(forces)
            if t - start < actor.settle - 1e-8:
                send(sock, {'Position': actor.stand.tolist()})
                continue
            imu = InertialVelocity([r[1] for r in imu_window], [r[2] for r in imu_window])
            support = actor.support_type(actor.support_cfg, list(load_window))
            active = t
        else:
            imu.advance(accel, gyro, interval)
        if -imu.projected_gravity[2] < math.cos(actor.env['fall_tilt_rad']):
            return policy_steps, 'tilt limit reached'
        if t - active >= seconds - 1e-8:
            return policy_steps, 'duration complete'
        elapsed = actor.dt if last_policy is None else t - last_policy
        if elapsed >= actor.dt - 1e-8:
            if abs(elapsed - actor.dt) > 1e-6:
                raise ValueError(f'World step must divide policy period {actor.dt}, got {elapsed}')
            if last_policy is not None:
                support.advance(forces)
            # Training differences torso positions over a policy interval and
            # expresses the result in the current torso frame.
            displacement = imu.torso_displacement
            velocity = np.zeros(3) if previous_displacement is None else (
                imu.rotation.T @ ((displacement - previous_displacement) / elapsed))
            previous_displacement = displacement.copy()
            actor.update(q, imu.projected_gravity, gyro - imu.gyro_bias, velocity, support.value, elapsed)
            gps_velocity = ('', '')
            if 'GPS' in frame:
                pos = values(frame['GPS'], 'Position', [3])
                rotation = values(frame['GPS'], 'Rotation', [9]).reshape(3, 3)
                if previous_gps is not None:
                    gps_velocity = (rotation.T @ ((pos - previous_gps) / elapsed))[:2]
                previous_gps = pos
            writer.writerow([t, policy_steps, actor.phase, *actor.command, *velocity[:2], *gps_velocity,
                             support.value, imu.projected_gravity[2], *actor.raw, *actor.target[actor.indices], *q])
            last_policy = t
            policy_steps += 1
        send(sock, {'Position': actor.target.tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--checkpoint', help='Checkpoint filename; default: highest saved step in the run')
    parser.add_argument('--command', type=float, nargs=3, metavar=('VX', 'VY', 'WZ'), default=[.07756587, 0., 0.])
    parser.add_argument('--seconds', type=float, default=5.)
    parser.add_argument('--port', type=int, default=1412)
    parser.add_argument('--log', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds must be finite and positive')
    run = args.run.resolve()
    checkpoint = args.checkpoint
    if checkpoint is None:
        folder = run / 'checkpoints'
        candidates = [folder / 'recovery_latest.pth', folder / 'latest.pth']
        candidates.extend(p for p in folder.glob('step_*.pth') if p.stem[5:].isdigit())
        available = next((p for p in candidates if p.is_file()), None)
        if available is None:
            parser.error(f'No saved checkpoint in {folder}')
        checkpoint = selected_checkpoint(run, available, follow_latest=True).name
    print(f'Loading {run / "checkpoints" / checkpoint}', flush=True)
    actor = WalkingActor(run, checkpoint, np.asarray(args.command))
    path = args.log or ROOT / 'runtime/naoserver_actor' / datetime.now().strftime('%Y%m%d_%H%M%S_%f.csv')
    with socket.create_connection(('127.0.0.1', args.port), timeout=10.) as sock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', newline='', encoding='utf-8') as log:
            steps, reason = run_episode(sock, actor, args.seconds, log)
    print(f'{steps} policy steps, {reason}. Log: {path}')


if __name__ == '__main__':
    main()
