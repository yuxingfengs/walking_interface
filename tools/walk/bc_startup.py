"""Initialize the estimator and replay incoming 40 ms samples off the LoLA loop."""
from concurrent.futures import ThreadPoolExecutor
import time

from bc.bc_forward_005.interface import ForwardWalkInput


def _initialize(accel, gyro, q, loads):
    state = ForwardWalkInput(accel, gyro, q, loads)
    return state, time.monotonic()


def _advance(previous, accel, gyro, q, loads):
    state, _ = previous.result()
    state.advance(accel, gyro, q, loads)
    return state, time.monotonic()


class BCStartup:
    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.latest = None
        self.updates = 0

    def initialize(self, imu, q, loads):
        # A gap during startup invalidates the previous window and its updates.
        if self.latest is not None:
            self.latest.cancel()
        self.updates = 0
        self.latest = self.worker.submit(_initialize, imu[:, 0], imu[:, 1], q, loads)

    def advance(self, pair, q, loads):
        self.latest = self.worker.submit(_advance, self.latest, pair[:, 0], pair[:, 1], q, loads)
        self.updates += 1

    def ready_before(self, feedback_time):
        if self.latest is not None and self.latest.done():
            state, completed = self.latest.result()
            if self.updates and completed <= feedback_time:
                return state
        return None

    def close(self):
        # The worker owns only sensor arrays. Never wait here before releasing LoLA.
        self.worker.shutdown(wait=False)
