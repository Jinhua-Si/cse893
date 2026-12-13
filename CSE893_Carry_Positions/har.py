"""Shared feature pipeline for the Shoaib benchmark and phone recordings."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

HZ, WINDOW, STEP = 50, 150, 75
POSITIONS = ("right_pocket", "belt", "wrist")
LABELS = ("stationary", "walking", "upstairs", "downstairs", "cycling")
ACTIVITY = dict(zip(
    ("sitting", "standing", "walking", "upstairs", "downstairs", "biking"),
    ("stationary", "stationary", "walking", "upstairs", "downstairs", "cycling"),
))
FILTER = butter(4, 15, fs=HZ, output="sos")
FREQ = np.fft.rfftfreq(WINDOW, 1 / HZ)


def windows(x, size=WINDOW, step=STEP):
    for start in range(0, len(x) - size + 1, step):
        yield start, x[start:start + size]


def features(x):
    """Return axis features followed by magnitude features."""
    signal = sosfiltfilt(FILTER, np.column_stack((x, np.linalg.norm(x, axis=1))), axis=0)
    return signal_stats(signal)


def signal_stats(signal):
    length = len(signal)
    freq = np.fft.rfftfreq(length, 1 / HZ)
    taper = np.hanning(length)
    mean = signal.mean(axis=0)
    spectrum = abs(np.fft.rfft(
        (signal - mean) * taper[:, None], axis=0
    )) ** 2 / (length * np.sum(taper ** 2))
    spectrum[1:-1 if length % 2 == 0 else None] *= 2
    dominant = freq[1:][spectrum[1:].argmax(axis=0)]
    dominant[spectrum[1:].sum(axis=0) < 1e-12] = 0
    stats = [mean, signal.std(axis=0), np.sqrt((signal**2).mean(axis=0)),
             np.ptp(signal, axis=0), dominant]
    for lo, hi in ((0.3, 2), (2, 5), (5, 10), (10, 16)):
        stats.append(spectrum[(freq >= lo) & (freq < hi)].sum(axis=0))
    return np.asarray(stats).T.ravel()


def recording_windows(frame, min_hz=30):
    """Yield end timestamps and regular 50 Hz acceleration windows."""
    t = frame.iloc[:, 0].to_numpy(dtype=float)
    xyz = frame.iloc[:, 1:4].to_numpy(dtype=float)
    if xyz.shape[1] != 3 or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Expected increasing time and three acceleration columns.")
    t = t - t[0]
    dt = np.median(np.diff(t))
    if not 1 / 500 <= dt <= 1 / min_hz:
        raise ValueError(f"Expected seconds and a sampling rate of {min_hz}–500 Hz.")
    invalid = ~np.isfinite(xyz).all(axis=1)
    boundaries = np.flatnonzero((np.diff(t) > max(0.12, 2.5 * dt)) | invalid[:-1] | invalid[1:]) + 1
    for idx in np.split(np.arange(len(t)), boundaries):
        if len(idx) < 2 or invalid[idx].any():
            continue
        # Interpolate to a regular grid. When downsampling, first limit bandwidth.
        source_t = t[idx[0]] + dt * np.arange(int(np.floor((t[idx[-1]] - t[idx[0]]) / dt + 1e-8)) + 1)
        if len(source_t) < WINDOW * (1 / HZ) / dt - 2:
            continue
        values = np.column_stack([np.interp(source_t, t[idx], xyz[idx, axis]) for axis in range(3)])
        if dt < 1 / HZ:
            values = sosfiltfilt(butter(4, 15, fs=1/dt, output="sos"), values, axis=0)
        grid = source_t[0] + np.arange(int(np.floor((source_t[-1] - source_t[0]) * HZ + 1e-8)) + 1) / HZ
        regular = np.column_stack([np.interp(grid, source_t, values[:, axis]) for axis in range(3)])
        for start, x in windows(regular):
            yield grid[start + WINDOW - 1], x


def phone_windows(frame):
    """Read a phyphox CSV with gravity, in seconds and m/s²."""
    for end, samples in recording_windows(frame):
        yield end, features(samples)
