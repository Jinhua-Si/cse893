"""Independent three-activity transfer check on SHL Preview's Bag position."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from final_train import metrics
from rich_features import gait_features

ROOT = Path(__file__).resolve().parent
CLASSES = {1: "stationary", 2: "walking", 4: "cycling"}
WINDOW = 300


def sampled_windows(day, cap):
    options = dict(sep=r"\s+", header=None, usecols=[0, 1], dtype=np.int64)
    label = pd.read_csv(day / "Label.txt", **options).to_numpy()
    motion = pd.read_csv(day / "Bag_Motion.txt", sep=r"\s+", header=None, usecols=[0, 1, 2, 3],
                         names=["ms", "x", "y", "z"])
    time = motion.ms.to_numpy()
    if not (np.diff(time) > 0).all() or not (np.diff(label[:, 0]) > 0).all():
        raise ValueError(f"Non-monotonic SHL timestamps in {day}")
    xyz = motion[["x", "y", "z"]].to_numpy()
    boundary = (np.diff(label[:, 0]) != 10) | (np.diff(label[:, 1]) != 0)
    edges = np.r_[0, np.flatnonzero(boundary) + 1, len(label)]
    starts = {code: [] for code in CLASSES}
    for begin, end in zip(edges[:-1], edges[1:]):
        code = label[begin, 1]
        if code in starts:
            starts[code].extend(np.arange(begin, end - WINDOW + 1, WINDOW))
    for code, name in CLASSES.items():
        targets = label[np.asarray(starts[code], dtype=int), 0]
        indexes = np.searchsorted(time, targets)
        good = []
        for i, target in zip(indexes, targets):
            if (i + WINDOW <= len(time) and
                    np.array_equal(time[i:i + WINDOW], target + 10 * np.arange(WINDOW)) and
                    np.isfinite(xyz[i:i + WINDOW]).all()):
                good.append(i)
        selected = np.linspace(0, len(good) - 1, min(cap, len(good)), dtype=int)
        for index in selected:
            i = good[index]
            yield name, resample_poly(xyz[i:i + WINDOW], 1, 2, axis=0, padtype="line")


def main(root, cap):
    paths = sorted(root.glob("User*/*/Bag_Motion.txt"))
    if len(paths) != 3 or len({p.parts[-3] for p in paths}) != 3:
        raise ValueError("Expected one SHL preview day for each of three distinct users.")
    results = ROOT / "results"
    models = {name: joblib.load(results / f"{name}.joblib")
              for name in ("guarded_universal", "carry_universal")}
    folds, counts = [], []
    with threadpool_limits(limits=2):
        for path in paths:
            subject = path.parts[-3]
            samples = list(sampled_windows(path.parent, cap))
            if not samples:
                raise ValueError(f"No labeled windows in {path.parent}")
            y = np.array([label for label, _ in samples])
            x = np.stack([gait_features(window) for _, window in samples])
            active = tuple(label for label in CLASSES.values() if label in y)
            counts.extend(dict(subject=subject, day=path.parent.name, label=label,
                               windows=int((y == label).sum())) for label in CLASSES.values())
            for name, model in models.items():
                folds.append(dict(dataset="shl_preview", position="bag", model=name, subject=subject,
                                  windows=len(y), scored_classes="|".join(active),
                                  **metrics(y, model.predict(x), active)))
            print(f"Scored {subject} ({len(y)} windows)", flush=True)
    detail = pd.DataFrame(folds)
    summary = detail.groupby(["dataset", "position", "model"], as_index=False).agg(
        participants=("subject", "nunique"), windows=("windows", "sum"),
        accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"),
        recall_stationary=("recall_stationary", "mean"),
        recall_walking=("recall_walking", "mean"), recall_cycling=("recall_cycling", "mean"))
    detail.to_csv(results / "shl_bag_folds.csv", index=False)
    summary.to_csv(results / "shl_bag_summary.csv", index=False)
    pd.DataFrame(counts).to_csv(results / "shl_bag_coverage.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shl", type=Path, required=True, help="Directory containing User1, User2 and User3.")
    parser.add_argument("--cap", type=int, default=300, help="Maximum windows per activity and user.")
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("--cap must be positive")
    main(args.shl, args.cap)
