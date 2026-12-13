"""Read smartwatch training data and a separate wrist IMU benchmark."""
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from har import recording_windows, windows
from improve import extract

HHAR_LABELS = {"bike": "cycling", "sit": "stationary", "stand": "stationary",
               "walk": "walking", "stairsup": "upstairs", "stairsdown": "downstairs"}
PAMAP_LABELS = {2: "stationary", 3: "stationary", 4: "walking", 6: "cycling",
                12: "upstairs", 13: "downstairs"}


def hhar_windows(path):
    columns = ["Creation_Time", "x", "y", "z", "User", "Device", "Model", "gt"]
    data = pd.read_csv(path, usecols=columns)
    for (subject, device, model), samples in data.groupby(["User", "Device", "Model"]):
        samples = samples.sort_values("Creation_Time", kind="stable")
        xyz = samples[["x", "y", "z"]].to_numpy()
        # Subtract the integer clock origin before converting nanoseconds to seconds.
        raw_time = samples.Creation_Time.to_numpy(dtype=np.int64)
        times = (raw_time - raw_time[0]) / 1e9
        activities = samples["gt"].fillna("").to_numpy()
        valid = np.isfinite(xyz).all(axis=1)
        dt = np.diff(times)
        split = ((activities[1:] != activities[:-1]) | ~valid[1:] | ~valid[:-1] |
                 (dt <= 0) | (dt > .20))
        bounds = np.r_[0, np.flatnonzero(split) + 1, len(xyz)]
        for start, end in zip(bounds[:-1], bounds[1:]):
            label = HHAR_LABELS.get(activities[start])
            if not label or end - start < 32 or not valid[start]:
                continue
            # Long known activity clips have a margin at their boundaries.
            t = times[start:end] - times[start]
            inset = (t >= .75) & (t <= t[-1] - .75)
            if inset.sum() < 32 or np.ptp(t[inset]) < 3:
                continue
            frame = pd.DataFrame(np.column_stack((t[inset], xyz[start:end][inset])))
            estimates = recording_windows(frame, min_hz=10)
            for i, (_, window) in enumerate(estimates):
                # Three-second hop limits redundancy across simultaneous devices.
                if i % 2 == 0:
                    yield str(subject), str(device), str(model), label, window


def pamap_windows(root):
    for path in sorted(root.rglob("Protocol/subject*.dat")):
        # Use only the wrist's ±16 g acceleration channels (m/s²).
        data = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 4, 5, 6]).to_numpy()
        t, labels = data[:, 0], data[:, 1]
        xyz = data[:, 2:]
        valid = np.isfinite(xyz).all(axis=1)
        dt = np.diff(t)
        cut = ((labels[1:] != labels[:-1]) | ~valid[1:] | ~valid[:-1] |
               (dt > .021) | (dt <= 0))
        bounds = np.r_[0, np.flatnonzero(cut) + 1, len(t)]
        for start, end in zip(bounds[:-1], bounds[1:]):
            label = PAMAP_LABELS.get(labels[start])
            if label is None or end - start < 300 or not valid[start]:
                continue
            regular = resample_poly(xyz[start:end], 1, 2, axis=0, padtype="line")
            for _, window in windows(regular):
                yield path.stem, "wrist_imu", "colibri", label, window


def features_from(iterator):
    rows, x = [], []
    for subject, device, model, label, samples in iterator:
        rows.append((subject, "wrist", label, device, model))
        x.append(extract(samples))
    meta = pd.DataFrame(rows, columns=["subject", "position", "label", "device", "device_model"])
    if not x:
        raise ValueError("No complete wearable windows were found.")
    return meta, np.stack(x)
