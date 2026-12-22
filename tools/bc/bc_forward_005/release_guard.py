"""Release all LoLA joints if the walking process exits during a trial."""
from contextlib import contextmanager
import multiprocessing
from multiprocessing import reduction
import os
import socket

import msgpack


def _watch(control):
    with control:
        # Keep terminal hangups and foreground interrupts in the walking process.
        if os.name == "posix":
            os.setsid()
        control.send_bytes(b"ready")
        try:
            release = control.recv_bytes()
        except EOFError:
            return  # The controller never acquired the robot.
        if os.name == "posix":
            sock = socket.socket(fileno=reduction.recv_handle(control))
        else:
            sock = socket.fromshare(control.recv_bytes())
        with sock:
            try:
                control.send_bytes(b"armed")
                if control.recv_bytes() == b"released":
                    return
            except (EOFError, OSError):
                pass  # The controller died or could not confirm its release.
            sock.settimeout(1.0)
            sock.sendall(release)


def _expect(control, message):
    if not control.poll(30) or control.recv_bytes() != message:
        raise RuntimeError("LoLA stiffness guard did not become " + message.decode())


@contextmanager
def guarded_robot(recorder, output, settings):
    # Spawn before connecting so interpreter startup does not delay a LoLA reply.
    ctx = multiprocessing.get_context("spawn")
    control, child = ctx.Pipe()
    guard = ctx.Process(target=_watch, args=(child,), name="lola-release")
    robot = None
    try:
        guard.start()
        child.close()
        _expect(control, b"ready")
        robot = recorder(output, settings)
        try:
            zero = [0.0] * len(robot.joints)
            release = msgpack.packb(dict(robot.commands, Stiffness=zero))
            control.send_bytes(release)
            if os.name == "posix":
                reduction.send_handle(control, robot.socket.fileno(), guard.pid)
            else:
                control.send_bytes(robot.socket.share(guard.pid))
            _expect(control, b"armed")
            yield robot
        finally:
            robot.phase = "release"
            robot.commands["Stiffness"] = [0.0] * len(robot.joints)
            robot.send()
            control.send_bytes(b"released")
    finally:
        child.close()
        control.close()  # EOF orders the guard to release if the send above failed.
        try:
            if guard.pid is not None:
                guard.join()
                if guard.exitcode:
                    raise RuntimeError("LoLA stiffness guard exited with code {}".format(guard.exitcode))
        finally:
            if robot is not None:
                robot.close()
