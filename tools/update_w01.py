"""Install a pinned W01 revision without opening LoLA or touching trial data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen


BASE = "https://raw.githubusercontent.com/yuxingfengs/walking_interface/{}/tools/"
FILES = """
Nao.py lola.py hardware_config.py hardware_limits.py hardware_log.py hardware_test.py
hardware_test_config.json hardware_trace.py prewalk_analysis.py sine_expert.py
walking_joint_limits.json
action/__init__.py action/_posture.py action/expert_ready.py action/pose_config.py
action/sit.py action/sit_stand.py action/stand_and_hold.py
action/helper_function/__init__.py action/helper_function/interpolate.py
action/helper_function/lola.py action/helper_function/nao.py
bc/bc_forward_005/interface.py bc/bc_forward_005/release_guard.py
bc/bc_forward_005/sensors/__init__.py bc/bc_forward_005/sensors/contact_velocity.py
bc/bc_forward_005/sensors/footstep_ik.py bc/bc_forward_005/sensors/nao_inertial_velocity.py
motion/__init__.py motion/measure.py static/__init__.py static/measure.py
walk/__init__.py walk/batch.py walk/bc_startup.py walk/measure.py walk/test_sine_tracking.py
""".split()


def install(root, revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Provide the full GitHub commit ID")
    target = root / "tools"
    if root.is_symlink() or target.is_symlink() or not (target / "hardware_test.py").is_file():
        raise ValueError("Expected an existing ~/yuxing/tools installation")
    for name in FILES:
        part = target
        for component in Path(name).parts:
            part = part / component
            if part.is_symlink():
                raise ValueError("Unexpected symlink: {}".format(part))
        if part.exists() and not part.is_file():
            raise ValueError("Expected file: {}".format(part))

    with tempfile.TemporaryDirectory(dir=str(root), prefix=".w01-") as tmp:
        stage = Path(tmp)

        def fetch(name):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(BASE.format(revision) + name, timeout=30) as response:
                data = response.read()
            if name.endswith(".py"):
                compile(data, name, "exec")
            path.write_bytes(data)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, FILES))
        check = ("import hardware_test, hardware_trace, walk.measure; "
                 "from hardware_config import load_config; "
                 "from hardware_limits import walking_limits; "
                 "walking_limits('walking_joint_limits.json'); "
                 "w = load_config()['walk']; print(w['sine_cycle_ms'], w['sine_tracking'])")
        subprocess.check_call([sys.executable, "-B", "-c", check], cwd=str(stage))
        subprocess.check_call([sys.executable, "-B", "-m", "unittest", "walk.test_sine_tracking"],
                              cwd=str(stage))
        expected = {name: (stage / name).read_bytes() for name in FILES}
        changes = [n for n in FILES if not (target / n).exists()
                   or (target / n).read_bytes() != expected[n]]
        if changes:
            # Keep rollback copies only until this install is complete.
            backup = stage / ".rollback"
            for name in changes:
                if (target / name).is_file():
                    (backup / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(target / name), str(backup / name))
            replaced = []
            try:
                for name in changes:
                    (target / name).parent.mkdir(parents=True, exist_ok=True)
                    (stage / name).replace(target / name)
                    replaced.append(name)
                for name in FILES:
                    if (target / name).read_bytes() != expected[name]:
                        raise RuntimeError("Installed file differs from GitHub: {}".format(name))
            except BaseException:
                for name in reversed(replaced):
                    if (backup / name).exists():
                        shutil.copy2(str(backup / name), str(target / name))
                    else:
                        (target / name).unlink()
                raise
        print("W01 OK", revision, "updated files:", len(changes))


if __name__ == "__main__":
    install(Path.home() / "yuxing", sys.argv[1])
