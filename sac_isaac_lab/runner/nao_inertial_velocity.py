"""Compatibility import for the shared Webots/NAO inertial velocity estimator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from environments.webots.nao_inertial_velocity import InertialVelocity, SENSOR_POSITION, rotation_increment
