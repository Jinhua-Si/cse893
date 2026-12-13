"""Prepare a recording for the activity timeline using the trained project models."""
from functools import lru_cache
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CSE893_Carry_Positions"))

from har import recording_windows
from rich_features import gait_features

MODEL_DIR = Path(__file__).resolve().parents[1] / "CSE893_Carry_Positions" / "results"
MODEL_NAMES = ("carry_universal", "guarded_universal", "wrist_expert")
FRAME_COLUMNS = ["Time (s)", "x", "y", "z"]
REFERENCE = "Reference activity"


@lru_cache(maxsize=len(MODEL_NAMES))
def load_model(name):
    return joblib.load(MODEL_DIR / f"{name}.joblib")


def analyze(frame, name, min_hz=10):
    frame = frame.copy()
    frame.iloc[:, :4] = frame.iloc[:, :4].astype(float)
    time = frame.iloc[:, 0].to_numpy(dtype=float)
    if len(time) < 2:
        raise ValueError("The recording needs at least three seconds of acceleration.")
    time = time - time[0]
    xyz = frame.iloc[:, 1:4].to_numpy(dtype=float)
    if np.isinf(xyz).any() or np.nanmax(np.abs(xyz), initial=0) > 2_000:
        raise ValueError("Check that the acceleration columns contain values in m/s².")
    ends, features = [], []
    for end, samples in recording_windows(frame, min_hz=min_hz):
        ends.append(end)
        features.append(gait_features(samples))
    if not features:
        raise ValueError("No complete three-second window. Check the recording duration and timestamps.")
    with threadpool_limits(limits=2):
        model = load_model(name)
        probabilities = model.predict_proba(np.stack(features))
    best = probabilities.argmax(axis=1)
    windows = []
    for end, index, scores in zip(ends, best, probabilities):
        item = {"end": round(end, 3), "label": str(model.classes_[index]),
                "score": round(float(scores[index]), 4)}
        if REFERENCE in frame:
            match = np.searchsorted(time, end + 1e-8, side="right") - 1
            item["reference"] = str(frame[REFERENCE].iloc[match])
        windows.append(item)

    # Retain the signal extrema in each time bucket for the display trace.
    # The model has already consumed the full-resolution recording.
    buckets = np.array_split(np.arange(len(time)), min(len(time), 650))
    keep = []
    for bucket in buckets:
        values = xyz[bucket]
        finite = np.isfinite(values).all(axis=1)
        indices = [bucket[0], bucket[-1]]
        if finite.any():
            valid = bucket[finite]
            subset = xyz[valid]
            indices.extend(valid[subset.argmin(axis=0)])
            indices.extend(valid[subset.argmax(axis=0)])
        keep.extend(sorted(set(indices)))
    dt = float(np.median(np.diff(time)))
    trace = []
    previous = None
    for i in keep:
        if not np.isfinite(xyz[i]).all():
            if trace and trace[-1] is not None:
                trace.append(None)
            previous = i
            continue
        if (previous is not None and trace and trace[-1] is not None and
                (np.diff(time[previous:i + 1]) > max(0.12, dt * 2.5)).any()):
            trace.append(None)
        trace.append([round(time[i], 3), *xyz[i].round(3).tolist()])
        previous = i
    return {"duration": round(float(time[-1]), 3), "sampleRate": round(1 / dt, 1),
            "trace": trace, "windows": windows}
