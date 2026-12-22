"""Short-run strapdown velocity for the Berlin United Webots NAO sensor mounts."""
import numpy as np

# Local coordinates in the teacher's Nao.proto, relative to the torso origin.
SENSOR_POSITION = np.array([-.008, .00606, .027])


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation_increment(vector):
    angle = np.linalg.norm(vector)
    cross = skew(vector)
    return (np.eye(3) + np.sinc(angle / np.pi) * cross
            + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * (cross @ cross))


def stationary_reference(stationary_accel, stationary_gyro):
    samples = np.asarray(stationary_accel, dtype=float)
    gyro = np.asarray(stationary_gyro, dtype=float)
    if (samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 16
            or gyro.shape != samples.shape or not np.isfinite([samples, gyro]).all()):
        raise ValueError('Need a finite stationary 3-axis IMU window')
    # Nao.proto mounts the accelerometer at Rx(pi), and the gyro at identity.
    forces = samples * [1., -1., -1.]
    reference = forces.mean(axis=0)
    magnitude = np.linalg.norm(reference)
    gyro_bias = gyro.mean(axis=0)
    if (abs(magnitude - 9.81) > 1. or forces.std(axis=0).max() > .5
            or np.linalg.norm(gyro_bias) > .12 or gyro.std(axis=0).max() > .1):
        raise ValueError('NAO must stand still for IMU calibration')
    up = reference / magnitude
    if up[2] < .85:
        raise ValueError('Standing specific force must point up in the torso frame')
    return reference, up, gyro_bias


class InertialVelocity:
    """Integrate specific force in a level frame, returning torso-frame velocity."""
    def __init__(self, stationary_accel, stationary_gyro):
        reference, up, self.gyro_bias = stationary_reference(stationary_accel, stationary_gyro)
        # Choose arbitrary initial heading. Body velocity is invariant to this choice.
        axis = np.cross(up, [0., 0., 1.])
        cross = skew(axis)
        self.rotation = np.eye(3) + cross + (cross @ cross) / (1. + up[2])
        self.bias = reference - 9.81 * up
        self.velocity = np.zeros(3)
        self.displacement = np.zeros(3)
        self.initial_offset = self.rotation @ SENSOR_POSITION
        self.last_accel = np.zeros(3)
        self.last_rate = np.asarray(stationary_gyro[-1]) - self.gyro_bias

    def advance(self, acceleration, gyro, dt):
        rate = gyro - self.gyro_bias
        self.rotation = self.rotation @ rotation_increment((self.last_rate + rate) * (.5 * dt))
        force = acceleration * np.array([1., -1., -1.]) - self.bias
        linear = self.rotation @ force - [0., 0., 9.81]
        dv = .5 * (self.last_accel + linear) * dt
        self.displacement += (self.velocity + .5 * dv) * dt
        self.velocity += dv
        self.last_accel, self.last_rate = linear, rate

    @property
    def torso_displacement(self):
        # A rotating torso moves the offset accelerometer even if the origin is fixed.
        return self.displacement - (self.rotation @ SENSOR_POSITION - self.initial_offset)

    @property
    def projected_gravity(self):
        return -self.rotation[2]
