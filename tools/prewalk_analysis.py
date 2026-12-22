"""Summarize stationary and externally supported joint recordings without a simulator."""
import csv
import json
import math
import statistics as stats
from itertools import groupby


# Allow timestamp jitter of half a nominal 12 ms LoLA interval.
MAX_CONTIGUOUS_MS = 18.


def result_paths(csv_path, joint):
    base = csv_path.parent / (csv_path.stem + "_summary.json")
    return [base, csv_path.with_name(csv_path.stem + "_response.svg")] if joint else [base]


def number(value):
    if value in ("", None):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"samples": 0}
    return dict(samples=len(values), mean=stats.mean(values), sd=stats.pstdev(values),
                median=stats.median(values), minimum=min(values), maximum=max(values))


def column(rows, key):
    return [number(row.get(key)) for row in rows]


def observed_speed(rows):
    speeds = []
    for i in range(4, len(rows)):
        window = rows[i-4:i+1]
        t = column(window, "recv_s")
        q = column(window, "q_enc_rad")
        if None in q or t[-1] <= t[0]:
            continue
        t_mean = stats.mean(t)
        x = [v - t_mean for v in t]
        speeds.append(sum(a*b for a, b in zip(x, q)) / sum(a*a for a in x))
    return {"window_frames": 5, "positive_peak_rad_s": max([0.] + speeds) if speeds else None,
            "negative_peak_rad_s": min([0.] + speeds) if speeds else None}


def periodic_fit(rows, time_key, angle_key, period=2.0):
    points = [(number(r[time_key]), number(r[angle_key])) for r in rows]
    points = [(t, q) for t, q in points if t is not None and q is not None]
    if len(points) < 4 or points[-1][0] - points[0][0] < 0.9 * period:
        return None
    omega = 2 * math.pi / period
    s, c, y = zip(*[(math.sin(omega*t), math.cos(omega*t), q) for t, q in points])
    centered = []
    for vector in (s, c, y):
        mean = stats.mean(vector)
        centered.append([v - mean for v in vector])
    s, c, y = centered
    ss = sum(v*v for v in s)
    cc = sum(v*v for v in c)
    sc = sum(a*b for a, b in zip(s, c))
    sy = sum(a*b for a, b in zip(s, y))
    cy = sum(a*b for a, b in zip(c, y))
    det = ss*cc-sc*sc
    if det <= 1e-12:
        return None
    a, b = (cc*sy-sc*cy)/det, (ss*cy-sc*sy)/det
    return math.hypot(a, b), math.atan2(b, a)


def movement_delay(rows, origin, direction, threshold):
    if origin is None or not direction:
        return None
    first = None
    for row in rows:
        angle = number(row["q_enc_rad"])
        if angle is None or direction*(angle-origin) < threshold:
            first = None
        elif first is None:
            first = float(row["recv_s"])
        else:
            return 1000*(first-float(rows[0]["send_s"]))
    return None


def position_at_40_ms(samples):
    """Keep the two actual observations even when a gap prevents interpolation."""
    before = after = None
    for elapsed, angle in samples:
        if math.isclose(elapsed, 40., abs_tol=1e-6):
            before = after = (elapsed, angle)
            break
        if elapsed > 40.:
            after = (elapsed, angle)
            break
        before = (elapsed, angle)

    def observation(point):
        return dict(elapsed_ms=point[0], encoder_rad=point[1]) if point else None

    result = dict(before=observation(before), after=observation(after),
                  method="unavailable", encoder_rad=None)
    if before and after and before[1] is not None and after[1] is not None:
        if before == after:
            result.update(method="measured", encoder_rad=before[1])
        elif after[0] - before[0] <= MAX_CONTIGUOUS_MS:
            fraction = (40. - before[0]) / (after[0] - before[0])
            result.update(method="interpolated", encoder_rad=before[1] + fraction*(after[1]-before[1]))
    return result


def step_response(rows, previous, threshold):
    target = float(rows[0]["q_cmd_rad"])
    delta = target - float(previous[-1]["q_cmd_rad"])
    direction = 1 if delta > 0 else -1
    baseline = [q for q in column(previous[-5:], "q_enc_rad") if q is not None]
    result = dict(phase=rows[0]["phase"], direction="positive" if delta > 0 else "negative",
                  delta_command_rad=delta, samples=len(rows))
    start = float(rows[0]["send_s"])
    series = [(float(r["recv_s"]), number(r["q_enc_rad"])) for r in rows]
    samples = [(1000*(t-start), q) for t, q in series]
    band = max(threshold, .05*abs(delta))
    snapshot = position_at_40_ms(samples)
    position = snapshot["encoder_rad"]
    initial = number(previous[-1]["q_enc_rad"])
    snapshot["encoder_deg"] = math.degrees(position) if position is not None else None
    snapshot["displacement_deg"] = (math.degrees(position-initial)
                                    if position is not None and initial is not None else None)
    result.update(target_rad=target, at_40_ms=snapshot,
                  arrival_tolerance_rad=band, settling_ms=None,
                  first_in_band_ms=next((ms for ms, q in samples
                                         if q is not None and abs(q-target) <= band), None))
    if not delta or not baseline:
        return result
    origin = stats.mean(baseline)
    result["onset_delay_ms"] = movement_delay(rows, origin, direction, threshold)
    points = [(t, q) for t, q in series if q is not None]
    if not points or len(points) != len(rows) or points[-1][0]-float(rows[0]["send_s"]) < .9:
        return result
    progress = [(t, direction*(q-origin)/abs(delta)) for t, q in points]
    t10 = next((t for t, u in progress if u >= .1), None)
    t90 = next((t for t, u in progress if u >= .9), None)
    result["rise_10_90_ms"] = 1000*(t90-t10) if t90 is not None and t10 is not None else None
    result["overshoot_rad"] = max(0., max(direction*(q-target) for t, q in points))
    result["steady_error_rad"] = stats.mean(target-q for t, q in points if t >= points[-1][0]-.1)
    settled = 0
    for i, (t, q) in enumerate(points):
        if abs(q-target) > band:
            settled = i + 1
        elif i and 1000*(t - points[i-1][0]) > MAX_CONTIGUOUS_MS:
            settled = i
    result["settling_ms"] = (1000*(points[settled][0]-float(rows[0]["send_s"]))
                             if settled < len(points) and points[-1][0]-points[settled][0] >= .1 else None)
    return result


def response(rows, waveform, sine_period=2.0):
    baseline = [r for r in rows if r["phase"] in ("", "baseline")]
    noise = describe(column(baseline, "q_enc_rad"))
    threshold = max(3*noise.get("sd", 0.), math.radians(.2))
    trials = []
    previous = []
    for phase, group in groupby(rows, key=lambda r: r["phase"]):
        block = list(group)
        if phase.startswith(waveform + "_"):
            if waveform == "step":
                for _, plateau in groupby(block, key=lambda r: r["q_cmd_rad"]):
                    plateau = list(plateau)
                    if previous and previous[-1]["q_cmd_rad"]:
                        trials.append(step_response(plateau, previous, threshold))
                    previous = plateau
            elif waveform == "sine":
                cmd = periodic_fit(block, "send_s", "q_cmd_rad", sine_period)
                enc = periodic_fit(block, "recv_s", "q_enc_rad", sine_period)
                trial = dict(phase=phase, samples=len(block))
                if cmd and enc and cmd[0] > 1e-9:
                    trial["amplitude_ratio"] = enc[0]/cmd[0]
                    trial["phase_lag_deg"] = ((math.degrees(cmd[1]-enc[1])+180)%360-180
                                              if enc[0] > 1e-9 else None)
                trials.append(trial)
            elif waveform == "smooth":
                trials.append(dict(phase=phase, onset_delay_ms=movement_delay(
                    block, noise.get("mean"), 1, threshold), **observed_speed(block)))
        previous = block
    medians = {}
    for direction in sorted({trial.get("direction", "cycle") for trial in trials}):
        subset = [r for r in trials if r.get("direction", "cycle") == direction]
        keys = set().union(*(r.keys() for r in subset)) - {
            "phase", "samples", "direction", "window_frames", "at_40_ms", "target_rad"}
        medians[direction] = {k: describe([r.get(k) for r in subset]).get("median") for k in sorted(keys)}
    return dict(baseline_rad=noise, onset_threshold_rad=threshold, trials=trials, medians=medians,
                observed_velocity=observed_speed(rows))


def response_plot(path, rows):
    series = [("Target", "send_s", "q_cmd_rad", "#245d9c"), ("Encoder", "recv_s", "q_enc_rad", "#b45021"),
              ("Error", "recv_s", "error_rad", "#35724b")]
    curves = []
    for label, x, y, color in series:
        values = [(number(r[x]), number(r[y])) for r in rows]
        curves.append((label, color, [(t, q) for t, q in values if t is not None and q is not None]))
    points = [p for _, _, line in curves for p in line]
    with path.open("x", encoding="utf-8") as out:
        out.write('<svg xmlns="http://www.w3.org/2000/svg" width="800" height="330" viewBox="0 0 800 330"><rect width="100%" height="100%" fill="white"/>')
        if points:
            t0 = next((t for t, _ in curves[0][2]), points[0][0])
            xmin, xmax = min(t for t, _ in points), max(t for t, _ in points)
            ymin, ymax = min(q for _, q in points), max(q for _, q in points)
            for i in range(5):
                f = i/4
                y, x = 270-230*f, 70+690*f
                out.write('<path d="M70 {0} H760" stroke="#ddd"/><text x="4" y="{0}">{1:.3f}</text>'.format(y, ymin+(ymax-ymin)*f))
                out.write('<text x="{0}" y="294" text-anchor="middle">{1:.2f}</text>'.format(x, xmin-t0+(xmax-xmin)*f))
            for i, (label, color, line) in enumerate(curves):
                coords = ' '.join('{:.2f},{:.2f}'.format(70+690*(t-xmin)/max(xmax-xmin,1e-9),
                                   270-230*(q-ymin)/max(ymax-ymin,1e-9)) for t,q in line)
                out.write('<polyline fill="none" stroke="{}" points="{}"/>'.format(color, coords))
                out.write('<text x="{}" y="23" fill="{}">{}</text>'.format(185+110*i,color,label))
        out.write('<text x="5" y="23">rad</text><text x="245" y="319">Time from first command (s)</text></svg>')


def write_report(csv_path, settings, joint, completed):
    with csv_path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    paths = result_paths(csv_path, joint)
    fields = rows[0].keys() if rows else []
    channels = [k for k in fields if k.startswith(("Gyroscope_", "Accelerometer_", "Angles_", "FSR_"))
                or k.endswith(("_load_n", "_load_fraction", "q_enc_rad", "error_rad", "current", "temperature"))]
    summary = {k: describe(column(rows, k)) for k in channels}
    intervals = [v for v in column(rows, "interval_ms") if v is not None]
    timing = describe(intervals)
    if intervals and timing["median"] > 0:
        timing["gaps_above_1_5x_median"] = sum(v > 1.5*timing["median"] for v in intervals)
    report = dict(settings=settings, completion_marker_seen=completed, frames=len(rows),
                  feedback_interval_ms=timing, channels=summary)
    if rows and settings.get("mode") == "imu-axis":
        first = float(rows[0]["recv_s"])
        baseline = [r for r in rows if float(r["recv_s"])-first < 1.]
        angles = []
        for i in range(3):
            rates = column(rows, "Gyroscope_" + str(i))
            bias = describe(rates[:len(baseline)]).get("mean")
            angle = None
            if completed and len(baseline) >= 2 and len(baseline) < len(rows) and None not in rates:
                total = 0.
                for j in range(len(baseline), len(rows)):
                    dt = float(rows[j]["recv_s"])-float(rows[j-1]["recv_s"])
                    total += (.5*(rates[j]+rates[j-1])-bias)*dt
                angle = math.degrees(total)
            angles.append(angle)
        expected_axis = "xyz".index(settings["axis"])
        measured = angles[expected_axis]
        report["manual_rotation"] = dict(gyro_integral_deg_xyz=angles, reference_deg=settings["angle_deg"],
                                         error_deg=None if measured is None else measured-settings["angle_deg"])
    if rows and settings.get("mode") in ("static", "support"):
        report["stationary_gyro_bias_rad_s"] = [summary["Gyroscope_"+str(i)].get("mean") for i in range(3)]
        if settings.get("reference_accel"):
            measured = [summary["Accelerometer_"+str(i)].get("mean") for i in range(3)]
            report["accel_minus_reference_m_s2"] = [a-b if a is not None else None
                                                    for a,b in zip(measured, settings["reference_accel"])]
        if settings.get("reference_load_n") is not None:
            total = [a+b for a,b in zip(column(rows,"left_load_n"), column(rows,"right_load_n"))
                     if a is not None and b is not None]
            report["load_minus_reference_n"] = stats.mean(total)-settings["reference_load_n"] if total else None
        if settings.get("condition") in ("left-loaded", "right-loaded"):
            share = summary["left_load_fraction"].get("median")
            report["heavier_side_matches_condition"] = (
                None if share is None else share > .5 if settings["condition"] == "left-loaded" else share < .5)
    if joint and settings.get("waveform"):
        sine_period = settings.get("motion_seconds", {}).get("sine", 2.0)
        report["response"] = response(rows, settings["waveform"], sine_period)
    with paths[0].open("x", encoding="utf-8") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
    if joint:
        response_plot(paths[1], rows)
    print("Prewalk report: {}".format(paths[0].resolve()))
