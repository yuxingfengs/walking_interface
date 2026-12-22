"""Export one joint, IMU and all eight FSR channels from a hardware test."""

import argparse
from collections import deque
import csv
import json
import math
import statistics
from pathlib import Path


MOTION_INTERVAL_S = 0.020


def motion_interval_issue(seconds):
    """Classify a feedback interval at the monotonic clock's nanosecond precision."""
    if not math.isfinite(seconds) or seconds <= 0:
        return "invalid_time"
    return "late_feedback" if round(seconds, 9) > MOTION_INTERVAL_S else ""


class PostureTiming:
    """Assess recorded intervals after release, never discarding original samples."""
    def __init__(self):
        self.intervals = []
        self.anomalies = []
        self.segment = 1
        self.run = self.longest = 0

    def annotate(self, row, now, previous):
        if previous is not None:
            issue = motion_interval_issue(now - previous)
            self.intervals.append(row["interval_ms"])
            row["timing_valid"] = int(not issue)
            row["timing_issue"] = issue
            if issue:
                self.anomalies.append(dict(frame=row["frame"], phase=row.get("phase"),
                                           interval_ms=row["interval_ms"], reason=issue))
                self.segment += 1
                self.run = 0
            else:
                self.run += 1
                self.longest = max(self.longest, self.run)
        row["timing_segment"] = self.segment

    def save(self, destination, completed):
        total = len(self.intervals)
        valid = total - len(self.anomalies)
        if not completed:
            assessment = "incomplete"
        elif not valid:
            assessment = "no_valid_intervals"
        else:
            assessment = "partial" if self.anomalies else "valid"
        report = dict(completed=completed, timing_assessment=assessment,
                      limit_ms=1000 * MOTION_INTERVAL_S, intervals=total,
                      valid_intervals=valid, invalid_intervals=len(self.anomalies),
                      valid_fraction=valid / total if total else None,
                      longest_valid_run_intervals=self.longest,
                      median_ms=statistics.median(self.intervals) if total else None,
                      max_ms=max(self.intervals, default=None), anomalies=self.anomalies)
        path = destination.with_name(destination.stem + "_timing.json")
        with path.open("x", encoding="utf-8") as dst:
            json.dump(report, dst, indent=2)
            dst.write("\n")
        print("{} timing: {} ({}/{} valid intervals), report: {}".format(
            destination.stem, assessment, valid, total, path))


def channel(values, index):
    if values is not None and index < len(values):
        return values[index]
    return None


class SineVelocityReplay:
    """Reconstruct the estimator's scheduled samples from recorded LoLA feedback."""
    def __init__(self, names, settings):
        import numpy as np

        self.period = settings["period_s"]
        if not math.isfinite(self.period) or self.period <= 0:
            raise ValueError("Invalid offline sine sampling period")
        wire = ["LHipYawPitch" if slot == "RHipYawPitch" else slot for slot in settings["slots"]]
        self.indices = [names.index(slot) for slot in wire]
        self.accel_scale = np.asarray(settings["accel_signs"]) * [1, -1, -1]
        self.gyro_scale = np.asarray(settings["gyro_signs"])
        self.load_scale = 9.80665 if settings["fsr_unit"] == "kg" else 1.
        self.feedback = deque()
        self.startup_history = settings.get("startup_timeout_s", 0.)
        self.state = None
        self.sample_time = None

    def record(self, t, sensors):
        self.feedback.append((t, sensors))
        # Keep the 16-sample calibration window and one bracketing frame.
        keep_from = t - 16 * self.period
        if self.sample_time is None:
            # The estimator may have calibrated before a long supported hold.
            keep_from -= self.startup_history
        else:
            keep_from = min(keep_from, self.sample_time)
        while len(self.feedback) > 2 and self.feedback[1][0] < keep_from:
            self.feedback.popleft()

    def velocity_at(self, t):
        # A held gait phase can delay the next target. Advance every elapsed
        # estimator period, independently of the number of targets sent.
        if self.sample_time is None:
            self._advance(t)
            self.sample_time = t
        while self.sample_time < t and self.sample_time + self.period <= t + 1e-9:
            stamp = min(t, self.sample_time + self.period)
            if stamp <= self.sample_time:
                raise ValueError("Offline sine sampling clock did not advance")
            self._advance(stamp)
            self.sample_time = stamp
        return self.state.body_velocity[:2].tolist()

    def _advance(self, t):
        import numpy as np
        from bc.bc_forward_005.interface import ForwardWalkInput

        times, packets = zip(*self.feedback)

        def interpolate(field, offsets):
            requested = t + offsets
            if requested[0] < times[0] or requested[-1] > times[-1]:
                raise ValueError("Incomplete LoLA feedback for offline sine velocity")
            hi = np.maximum(1, np.searchsorted(times, requested))
            before = np.array([packets[i-1][field] for i in hi])
            after = np.array([packets[i][field] for i in hi])
            stamps = np.asarray(times)
            weight = (requested - stamps[hi-1]) / (stamps[hi] - stamps[hi-1])
            return before + weight[:, None] * (after-before)

        imu_offsets = np.arange(-24 if self.state is None else -1, 1) * (self.period / 2)
        load_offsets = np.arange(-15 if self.state is None else 0, 1) * self.period
        accel = interpolate("Accelerometer", imu_offsets) * self.accel_scale
        gyro = interpolate("Gyroscope", imu_offsets) * self.gyro_scale
        q = interpolate("Position", np.array([0.]))[0, self.indices]
        fsr = interpolate("FSR", load_offsets)
        loads = fsr.reshape(-1, 2, 4).sum(axis=2) * self.load_scale
        if self.state is None:
            self.state = ForwardWalkInput(accel, gyro, q, loads)
        else:
            self.state.advance(accel, gyro, q, loads[-1])


def export(source, destination, joint=None, analyze=False):
    groups = {"Angles": 2, "Accelerometer": 3, "Gyroscope": 3, "FSR": 8}
    joint_fields = ("q_cmd_rad", "stiffness_cmd", "q_enc_rad", "error_rad",
                    "current", "temperature", "status")
    previous = command = decision = None
    tracking_hold = None
    history = feedback_frame = None
    replay = None
    step_start = step_target = previous_angle = None
    step_index = 0
    stationary = []
    completed = False
    timing = None
    with source.open(encoding="utf-8") as src, destination.open("x", newline="") as dst:
        for line in src:
            event = json.loads(line)
            kind = event["event"]
            if kind == "session":
                start = event["t"]
                settings = event.get("settings", {})
                if settings.get("mode") == "motion":
                    timing = PostureTiming()
                bc_walk = settings.get("mode") == "bc-walk"
                sine_walk = settings.get("mode") == "sine-walk"
                if bc_walk or sine_walk:
                    history = deque(maxlen=settings.get("feedback_delay_frames", 4))
                prewalk = settings.get("mode") in ("static", "imu-axis", "support", "joint", "walking-joints")
                if analyze and joint is None:
                    joint = settings.get("joint")
                step_trace = (settings.get("waveform") == "step" and joint is not None
                              and joint == settings.get("joint"))
            elif kind == "test_complete":
                completed = True
            elif kind == "static_start":
                if settings.get("csv_phase") == event.get("pose", "standing") + "_static":
                    start = event["t"]
            elif kind == "layout":
                names = event["joints"]
                if sine_walk and settings.get("velocity_estimation") == "offline":
                    replay = SineVelocityReplay(names, settings)
                indices = [names.index(joint)] if joint else range(len(names))
                prefixes = ["" if joint else names[i] + "_" for i in indices]
                fields = ["frame", "recv_s", "interval_ms", "send_s", "phase"]
                if timing is not None:
                    fields.extend(("timing_valid", "timing_issue", "timing_segment"))
                if step_trace:
                    fields.extend(("step_index", "step_elapsed_ms", "encoder_delta_deg"))
                if bc_walk:
                    fields.extend(("bc_step", "vx_cmd_m_s", "vx_est_m_s", "vy_est_m_s"))
                if sine_walk:
                    fields.extend(("sine_step", "gait_phase", "vx_est_m_s", "vy_est_m_s"))
                    if settings.get("sine_tracking"):
                        fields.extend(("hold_frame", "hold_joint", "hold_target_rad", "hold_encoder_rad",
                                       "hold_error_rad", "hold_repeats"))
                    if settings.get("standing_velocity") == "online":
                        fields.extend(("standing_vx_m_s", "standing_vy_m_s", "standing_velocity_age_ms"))
                    if replay is not None and "sine_walk_stop_ms" in settings:
                        fields.append("velocity_age_ms")
                if prewalk or sine_walk:
                    fields.extend(("left_load_n", "right_load_n", "left_load_fraction"))
                if history is not None:
                    fields.extend(("aligned_cmd_frame", "aligned_age_ms"))
                    joint_fields += ("q_cmd_delayed_rad", "error_delayed_rad")
                fields.extend(prefix + field for prefix in prefixes for field in joint_fields)
                fields.extend("{}_{}".format(key, i) for key, size in groups.items() for i in range(size))
                writer = csv.DictWriter(dst, fields)
                writer.writeheader()
            elif kind in ("bc_decision", "sine_target"):
                decision = event
                if replay is not None and kind == "sine_target":
                    startup = event.get("startup", {})
                    if "seed_time" in startup:
                        # Recreate the same calibration and pre-walk updates.
                        replay.velocity_at(startup["seed_time"])
                    decision["velocity_m_s"] = replay.velocity_at(event["sample_time"])
            elif kind == "sine_tracking_hold":
                tracking_hold = event
            elif kind == "command":
                tracking_hold = None
                command = event
                if history is not None:
                    # The reply to feedback n is issued after that feedback was recorded.
                    if command["phase"] in ("sine_walk", "bc_walk") and feedback_frame is not None:
                        history.append((feedback_frame, command))
                    else:
                        history.clear()
            elif kind == "feedback":
                if settings.get("csv_phase") and (command is None or command["phase"] != settings["csv_phase"]):
                    continue
                packet = event["sensors"]
                now = event["t"]
                if replay is not None:
                    replay.record(now, packet)
                row = dict(frame=event["frame"], recv_s=now-start)
                aligned = None
                if history is not None:
                    feedback_frame = event["frame"]
                    if previous is not None and motion_interval_issue(now - previous):
                        history.clear()
                    if history and feedback_frame - history[0][0] == history.maxlen:
                        frame, aligned = history[0]
                        row.update(aligned_cmd_frame=frame, aligned_age_ms=1000 * (now - aligned["sent"]))
                if previous is not None:
                    row["interval_ms"] = 1000 * (now - previous)
                if command:
                    row.update(send_s=command["sent"]-start, phase=command["phase"])
                    if bc_walk and command["phase"] == "bc_walk" and decision:
                        obs = decision["observation"]
                        row.update(bc_step=decision["step"], vx_cmd_m_s=obs[5],
                                   vx_est_m_s=obs[44], vy_est_m_s=obs[45])
                    if sine_walk and command["phase"] == "sine_walk" and decision:
                        # As with q_cmd_rad, annotate the preceding command, using
                        # the encoder sample that triggered it (one frame earlier).
                        if tracking_hold is not None:
                            for key in ("frame", "joint", "target_rad", "encoder_rad", "error_rad", "repeats"):
                                row["hold_" + key] = tracking_hold[key]
                        vx, vy = decision["velocity_m_s"]
                        row.update(sine_step=decision["step"], gait_phase=decision["gait_phase"],
                                   vx_est_m_s=vx, vy_est_m_s=vy)
                        startup = decision.get("startup", {})
                        if "standing_velocity_m_s" in startup:
                            vx0, vy0 = startup["standing_velocity_m_s"]
                            row.update(standing_vx_m_s=vx0, standing_vy_m_s=vy0,
                                       standing_velocity_age_ms=startup["velocity_age_ms"])
                        if replay is not None and "sine_walk_stop_ms" in settings:
                            row["velocity_age_ms"] = (now - replay.sample_time) * 1000
                if timing is not None:
                    timing.annotate(row, now, previous)
                previous = now
                for index, prefix in zip(indices, prefixes):
                    angle = channel(packet.get("Position"), index)
                    row[prefix + "q_enc_rad"] = angle
                    for sensor in ("Current", "Temperature", "Status"):
                        row[prefix + sensor.lower()] = channel(packet.get(sensor), index)
                    if command:
                        target = channel(command["position"], index)
                        row[prefix + "q_cmd_rad"] = target
                        row[prefix + "stiffness_cmd"] = channel(command["stiffness"], index)
                        if angle is not None and target is not None:
                            row[prefix + "error_rad"] = target - angle
                    if aligned is not None:
                        delayed = channel(aligned["position"], index)
                        row[prefix + "q_cmd_delayed_rad"] = delayed
                        if angle is not None and delayed is not None:
                            row[prefix + "error_delayed_rad"] = delayed - angle
                    if step_trace:
                        if command and command["phase"].startswith("step_"):
                            if target != step_target:
                                step_start = command["sent"]
                                step_target = target
                                step_index += 1
                            row["step_index"] = step_index
                            row["step_elapsed_ms"] = 1000 * (now - step_start)
                            if previous_angle is not None and angle is not None:
                                row["encoder_delta_deg"] = math.degrees(angle - previous_angle)
                        else:
                            step_target = None
                        previous_angle = angle
                    if joint and (not command or command["phase"] == "baseline"):
                        if angle is not None and math.isfinite(angle):
                            stationary.append(angle)
                for key, size in groups.items():
                    for i in range(size):
                        row["{}_{}".format(key, i)] = channel(packet.get(key), i)
                if (prewalk or sine_walk) and settings.get("fsr_unit") in ("kg", "N"):
                    scale = 9.80665 if settings["fsr_unit"] == "kg" else 1.
                    loads = []
                    for side, first in (("left", 0), ("right", 4)):
                        values = [row["FSR_{}".format(i)] for i in range(first, first + 4)]
                        if all(v is not None and math.isfinite(v) for v in values):
                            force = sum(values) * scale
                            row[side + "_load_n"] = force
                            loads.append(force)
                    if len(loads) == 2 and min(loads) >= 0 and sum(loads) > 0:
                        row["left_load_fraction"] = loads[0] / sum(loads)
                writer.writerow(row)
    if timing is not None:
        timing.save(destination, completed)
    if stationary:
        print("{} baseline: {} samples, mean {:.6f} rad, noise SD {:.4f} deg".format(
            joint, len(stationary), statistics.mean(stationary),
            math.degrees(statistics.pstdev(stationary))))
    if analyze and prewalk:
        from prewalk_analysis import write_report
        write_report(destination, settings, joint, completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--joint", help="select one joint")
    parser.add_argument("--analyze", action="store_true", help="also generate the prewalk report from this recording")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.joint, args.analyze)
