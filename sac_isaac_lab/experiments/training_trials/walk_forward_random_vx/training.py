"""Sample per-robot forward speeds after the optional fixed command stage."""
import numpy as np
from basewalk.omni_stages import WalkCommands


class ForwardCommands(WalkCommands):
    def __init__(self, cfg, state=None):
        super().__init__(cfg, state)
        self.robot_index = (state or {}).get('robot_index', 0)
        self.seed = cfg['seed']
        self.speed_range = cfg['environment']['command_ranges'][0]
        self.random_start = 0 if cfg['training'].get('fixed_env_steps') == 0 else None
        self.block = None

    def command(self, error, speed):
        target = self.commands[0].copy()
        if self.random_start is not None:
            block = (self.step - self.random_start) // self.hold
            if block != self.block:
                rng = np.random.default_rng([self.seed, self.robot_index, block])
                self.speed = rng.uniform(*self.speed_range)
                self.block = block
            target[0] = self.speed
        return target


command_schedule = ForwardCommands
