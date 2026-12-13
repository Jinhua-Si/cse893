"""Acceleration features that preserve motion patterns across device axes."""
import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from har import HZ, WINDOW, signal_stats

# Low-frequency bands are shared by the 50 Hz and ~15.5 Hz recordings.
FILTER_7HZ = butter(4, 7, fs=HZ, output="sos")
FREQUENCIES = np.fft.rfftfreq(WINDOW, d=1 / HZ)
TAPER = np.hanning(WINDOW)[:, None]
BAND_EDGES = (0.3, 0.8, 1.3, 1.8, 2.3, 3, 4, 5, 7.1)
BANDS = [(FREQUENCIES >= low) & (FREQUENCIES < high)
         for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:])]
LAG_BANDS = (slice(12, 23), slice(23, 37), slice(37, 57), slice(57, 76))


def low_rate(samples):
    """Simulate a 15 Hz acquisition, then interpolate to the deployment grid."""
    reduced = resample_poly(samples, 3, 10, axis=0, padtype="line")
    grid = np.arange(len(samples)) / HZ
    slow_grid = np.arange(len(reduced)) / 15
    return np.column_stack([np.interp(grid, slow_grid, col) for col in reduced.T])


def gait_features(samples):
    """Summarize cadence, periodicity, and amplitude in three projected channels."""
    filtered = sosfiltfilt(FILTER_7HZ, samples, axis=0)
    gravity = filtered.mean(axis=0)
    direction = gravity / max(np.linalg.norm(gravity), 1e-8)
    motion = filtered - gravity
    vertical = motion @ direction
    horizontal = np.linalg.norm(motion - vertical[:, None] * direction, axis=1)
    channels = np.column_stack((vertical, horizontal, np.linalg.norm(filtered, axis=1)))
    center = channels - channels.mean(axis=0)
    power = abs(np.fft.rfft(center * TAPER, axis=0)) ** 2
    band_power = np.stack([power[band].sum(axis=0) for band in BANDS])
    total = band_power.sum(axis=0)
    proportion = band_power / np.maximum(total, 1e-9)
    entropy = -(proportion * np.log(np.maximum(proportion, 1e-9))).sum(axis=0)
    slopes = np.diff(channels, axis=0) * HZ
    quantiles = np.quantile(channels, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    periodicity = []
    cadence = []
    for z in center.T:
        ac = np.correlate(z, z, mode="full")[WINDOW-1:]
        ac /= max(ac[0], 1e-9)
        periodicity.extend(ac[lag].max() for lag in LAG_BANDS)
        pks, _ = find_peaks(z, distance=12, prominence=max(0.15, 0.5 * z.std()))
        cadence.extend((len(pks) / (WINDOW / HZ),
                        np.median(np.diff(pks)) / HZ if len(pks) > 1 else 0))
    return np.r_[signal_stats(channels), quantiles.ravel(),
                 np.sqrt(np.mean(slopes**2, axis=0)), np.log1p(total),
                 proportion.ravel(), entropy, periodicity, cadence]
