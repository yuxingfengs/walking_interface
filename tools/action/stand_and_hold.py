"""Sit, stand and hold the final targets until the optional walking handoff."""
from .sit import sit
from .sit_stand import stand


def stand_and_hold(nao, handoff=False):
    if handoff:
        import select
        import sys
        import termios
        nao.robot.phase = "standing_sequence"
    if not sit(nao) or not stand(nao):
        return
    if handoff:
        nao.robot.phase = "standing_hold"
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        print("Standing hold. Press Enter to start the sine walk.", flush=True)
    else:
        print("Standing interpolation complete. Holding final joint commands.", flush=True)
    while nao.update():
        if handoff and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                raise EOFError("Terminal disconnected during standing hold")
            if line in ("\n", "\r\n"):
                return


if __name__ == "__main__":
    from .helper_function.nao import Nao

    stand_and_hold(Nao())
