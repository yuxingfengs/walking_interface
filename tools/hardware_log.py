"""Buffer LoLA traces outside the controller. Write files only after pipe EOF."""
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import msgpack

try:
    from resource import getrusage, RUSAGE_THREAD
except ImportError:  # Linux supplies per-thread context switch counters.
    getrusage = None


class MemoryTrace:
    """A separate process retains complete events even if the controller dies."""
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path).resolve()
        self.raw = self.csv_path.with_suffix(".jsonl")
        self.report = self.csv_path.with_name(self.csv_path.stem + "_latency.json")
        for path in (self.csv_path, self.raw, self.report):
            if path.exists():
                raise FileExistsError(str(path))
        self.pending = bytearray()
        self.closed = False
        self.worker = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--collect", str(self.csv_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
            start_new_session=(os.name == "posix"))
        try:
            if self.worker.stdout.readline() != b"ready\n":
                raise RuntimeError("Could not reserve trace " + str(self.raw))
            self.pipe = self.worker.stdin.fileno()
            if os.name == "posix":
                os.set_blocking(self.pipe, False)
        except BaseException:
            self.worker.stdin.close()
            self.worker.wait()
            raise
        finally:
            self.worker.stdout.close()

    def record(self, row):
        # Snapshot mutable LoLA arrays now. No JSON, file flush or waiting for
        # the collector on the NAO control thread.
        self.pending.extend(msgpack.packb(row, use_bin_type=True))
        try:
            written = os.write(self.pipe, self.pending)
        except BlockingIOError:
            written = 0
        del self.pending[:written]
        if len(self.pending) > 256 * 1024:
            raise RuntimeError("Trace collector stalled, stopping the test")

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            # Only drain after the robot connection has been released.
            if os.name == "posix":
                os.set_blocking(self.pipe, True)
            self.pending.extend(msgpack.packb(None))
            while self.pending:
                written = os.write(self.pipe, self.pending)
                del self.pending[:written]
        finally:
            self.worker.stdin.close()
            status = self.worker.wait()
        if status:
            raise RuntimeError("Trace export failed, check " + str(self.raw))
        if self.csv_path.exists():
            print("Saved CSV: {}".format(self.csv_path))
            print("Latency report: {}".format(self.report))


class CycleTiming:
    """Measure feedback-to-feedback wall time, controller CPU time and GC pauses."""
    def __init__(self):
        self.collections = []
        self.gc_start = None
        self.start = None
        gc.callbacks.append(self._gc)

    def _gc(self, phase, info):
        if phase == "start":
            self.gc_start = time.monotonic()
        elif self.gc_start is not None:
            self.collections.append((self.gc_start, time.monotonic(), info["generation"]))
            self.gc_start = None

    def close(self):
        gc.callbacks.remove(self._gc)

    def receive(self, now, read_start):
        cpu = time.thread_time()
        usage = getrusage(RUSAGE_THREAD) if getrusage else None
        result = None
        if self.start is not None:
            before = self.start
            stages = {}
            for name, end in self.marks + [("other", read_start), ("read", now)]:
                stages[name] = (end - before) * 1000
                before = end
            result = dict(interval_ms=(now-self.start)*1000, cpu_ms=(cpu-self.cpu)*1000,
                          stages_ms=stages, gc_events=self.collections)
            if usage is not None:
                result.update(voluntary_switches=usage.ru_nvcsw - self.usage.ru_nvcsw,
                              involuntary_switches=usage.ru_nivcsw - self.usage.ru_nivcsw,
                              major_faults=usage.ru_majflt - self.usage.ru_majflt)
        self.usage = usage
        self.start, self.cpu = now, cpu
        self.collections = []
        self.marks = []
        return result

    def mark(self, name, stamp):
        if self.start is not None:
            self.marks.append((name, stamp))


def _collect(csv_path):
    # No LoLA socket is inherited. EOF occurs on close, SIGKILL or a crash.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raw = csv_path.with_suffix(".jsonl")
    report = csv_path.with_name(csv_path.stem + "_latency.json")
    with raw.open("x", encoding="utf-8") as dst:
        sys.stdout.buffer.write(b"ready\n")
        sys.stdout.flush()
        sys.stdout = open(os.devnull, "w")
        # Keep packed records in memory. An incomplete final message is ignored.
        data = sys.stdin.buffer.read()
        unpacker = msgpack.Unpacker(raw=False, max_buffer_size=0)
        unpacker.feed(data)
        clean = complete = has_feedback = False
        settings = None
        slow = []
        intervals = collections_seen = 0
        for row in unpacker:
            if row is None:
                clean = True
                break
            dst.write(json.dumps(row) + "\n")
            kind = row["event"]
            if kind == "session":
                settings = row["settings"]
            elif kind == "test_complete":
                complete = True
            elif kind == "feedback":
                has_feedback = True
            elif kind == "cycle_timing":
                intervals += 1
                collections_seen += len(row["gc_events"])
                if row["interval_ms"] > 18:
                    slow.append(row)
    if settings is None:
        raw.unlink()
        return
    with report.open("x", encoding="utf-8") as out:
        json.dump(dict(controller_closed=clean, test_complete=complete, intervals=intervals,
                       gc_count=collections_seen, threshold_ms=18, slow_intervals=slow), out, indent=2)
    if has_feedback:
        from hardware_trace import export
        analyze = settings["mode"] in ("static", "support", "imu-axis", "joint", "walking-joints")
        export(raw, csv_path, settings.get("joint"), analyze=analyze)


def _probe(source):
    """Replay only the logger at LoLA cadence, without opening any robot socket."""
    import tempfile

    frames = []
    with source.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["event"] == "feedback":
                frames.append([])
            if frames and row["event"] in ("feedback", "command", "sine_target", "bc_decision"):
                frames[-1].append(row)
    if not frames:
        raise ValueError("No feedback frames in " + str(source))
    # Keep both runs on the filesystem of the original result. No fsync was
    # present in the original loop, so do not add one in this comparison.
    results = {}
    with tempfile.TemporaryDirectory(dir=str(source.resolve().parent)) as folder:
        for mode in ("original", "buffered"):
            gc.collect()
            path = Path(folder)
            trace = ((path / "old.jsonl").open("x", encoding="utf-8")
                     if mode == "original" else MemoryTrace(path / "buffered.csv"))
            timing = CycleTiming()
            slow = []
            peaks = {}
            try:
                # Only test the transport. Discard the temporary buffered copy at EOF.
                base = due = time.monotonic()
                for i, frame in enumerate(frames):
                    remaining = due - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                    start = time.monotonic()
                    cpu = time.thread_time()
                    stages = {"wake_late": max(0., start-due)*1000}
                    for row in frame:
                        t = time.monotonic()
                        if mode == "original":
                            encoded = json.dumps(row) + "\n"
                            packed = time.monotonic()
                            trace.write(encoded)
                            written = time.monotonic()
                            trace.flush()
                            durations = (("encode", packed-t), ("write", written-packed),
                                         ("flush", time.monotonic()-written))
                        else:
                            trace.record(row)
                            durations = (("buffer", time.monotonic()-t),)
                        for key, elapsed in durations:
                            stages[key] = stages.get(key, 0.) + elapsed*1000
                    wall = (time.monotonic()-start)*1000
                    cpu_ms = (time.thread_time()-cpu)*1000
                    for key, value in stages.items():
                        peaks[key] = max(peaks.get(key, 0.), value)
                    if wall >= 5 or stages["wake_late"] >= 5:
                        slow.append(dict(frame=i+1, elapsed_s=start-base, wall_ms=wall, cpu_ms=cpu_ms,
                                         stages_ms=stages, gc_events=timing.collections))
                    timing.collections = []
                    due = max(due + .012, time.monotonic())
                results[mode] = dict(frames=len(frames), peaks_ms=peaks, slow=slow)
            finally:
                timing.close()
                trace.close()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        _probe(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--collect":
        _collect(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: python3 hardware_log.py --probe recording.jsonl")
