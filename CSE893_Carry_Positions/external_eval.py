"""Evaluate frozen Shoaib models on independently recorded UNIUD sessions."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from final_train import MODEL_COLUMNS, SEED, TREES, feature_vector, metrics
from har import recording_windows
from train import forest

LABEL_MAP = {"sitting": "stationary", "walking": "walking",
             "climbing_stairs": "upstairs", "down_stairs": "downstairs"}
EXTERNAL_LABELS = tuple(LABEL_MAP.values())
POSITIONS = ("pocket", "wrist")
COLUMNS = ["ms", "x_acc", "y_acc", "z_acc"]
TIME_COLUMNS = ["Time (s)", "x", "y", "z"]


def clips(root, position):
    data = pd.read_csv(root / f"{position}.csv")
    for subject, group in data.groupby("subject"):
        group = group.sort_values("sample")
        delta = group.ms.diff()
        new_clip = (group.activity.ne(group.activity.shift()) |
                    delta.gt(170) | delta.le(0) | group["sample"].diff().ne(1))
        for _, clip in group.groupby(new_clip.cumsum()):
            label = LABEL_MAP.get(clip.activity.iloc[0])
            if label is None or len(clip) < 45:
                continue
            frame = clip[COLUMNS].copy()
            frame.columns = TIME_COLUMNS
            frame["Time (s)"] = (frame["Time (s)"] - frame["Time (s)"].iloc[0]) / 1000
            yield int(subject), label, frame


def evaluate(data, trained, out, demo):
    out.mkdir(parents=True, exist_ok=True)
    vectors, records = [], []
    for pos in POSITIONS:
        timeline = []
        for subject, label, frame in clips(data, pos):
            for end, samples in recording_windows(frame, min_hz=10):
                vectors.append(feature_vector(samples))
                records.append((subject, pos, label, end))
            if subject == 1:
                offset = timeline[-1]["Time (s)"].iloc[-1] + 1 if timeline else 0
                timeline.append(frame.assign(**{"Time (s)": frame["Time (s)"]+offset,
                                                "Reference activity": label}))
        if timeline:
            demo.mkdir(parents=True, exist_ok=True)
            pd.concat(timeline).to_csv(demo / f"uniud_subject1_{pos}.csv", index=False)
    meta = pd.DataFrame(records, columns=["subject", "position", "label", "end_s"])
    x = np.stack(vectors)
    predictions, scores = [], []
    for name, cols in MODEL_COLUMNS.items():
        model = joblib.load(trained / f"{name}.joblib")
        pred = model.predict(x[:, cols])
        predictions.append(meta.assign(model=name, predicted=pred))
    # Separate labeled-target reference. This uses the same features but fits a
    # new four-class forest on nine other UNIUD participants in each fold.
    cols = MODEL_COLUMNS["axes_gravity"]
    for subject in sorted(meta.subject.unique()):
        target = meta.subject == subject
        model = forest(SEED, TREES).fit(x[~target][:, cols], meta.label[~target])
        predictions.append(meta[target].assign(
            model="uniud_trained_four_class", predicted=model.predict(x[target][:, cols])))
    preds = pd.concat(predictions, ignore_index=True)
    for (name, pos, subject), f in preds.groupby(["model", "position", "subject"]):
        scores.append(dict(model=name, position=pos, subject=subject, windows=len(f),
                           cycling_predictions=int((f.predicted == "cycling").sum()),
                           **metrics(f.label.to_numpy(), f.predicted.to_numpy(), EXTERNAL_LABELS)))
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "fold_scores.csv", index=False)
    scores.groupby(["model", "position"], as_index=False).agg(
        accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"),
        walking_recall=("recall_walking", "mean"), upstairs_recall=("recall_upstairs", "mean"),
        downstairs_recall=("recall_downstairs", "mean"), stationary_recall=("recall_stationary", "mean"),
        windows=("windows", "sum"), cycling_predictions=("cycling_predictions", "sum")
    ).to_csv(out / "summary.csv", index=False)
    preds.to_csv(out / "predictions.csv", index=False)
    print(pd.read_csv(out / "summary.csv").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trained", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("external_results"))
    parser.add_argument("--demo", type=Path, default=Path("demo"))
    args = parser.parse_args()
    evaluate(args.data, args.trained, args.out, args.demo)
