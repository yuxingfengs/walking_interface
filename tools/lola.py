"""Compatibility entry point for the original LoLA scripts."""
from action.helper_function.lola import Robot, main, print_sensor_packet

__all__ = ["Robot", "main"]

if __name__ == "__main__":
    print_sensor_packet()
