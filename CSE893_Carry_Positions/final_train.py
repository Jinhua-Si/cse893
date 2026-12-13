"""Train the frozen deployment model and run subject-disjoint benchmark evaluations."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from gravity_experiment import augmented
from har import features, LABELS, POSITIONS
from train import forest, load, matched

SEED, TREES = 893, 80
MODEL_COLUMNS = {"axes": slice(0, 27), "magnitude": slice(27, 36),
                 "axes_gravity": list(range(27)) + list(range(36, 54))}
DEFAULT_MODEL = "axes_gravity"


def feature_vector(samples):
    gravity = augmented(samples)[27:]
    return np.r_[features(samples), gravity]


def fit(x, meta, ids, name):
    return forest(SEED, TREES).fit(x[ids][:, MODEL_COLUMNS[name]], meta.label.iloc[ids])


def metrics(y, pred, labels=LABELS):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            **{f"recall_{a}": float(np.mean(pred[y == a] == a)) if (y == a).any() else np.nan
               for a in labels}}


def evaluate(data, out):
    out.mkdir(parents=True, exist_ok=True)
    meta, x, audit = load(data, feature_vector, {"upsatirs": "upstairs"})
    audit.to_csv(out / "input_audit.csv", index=False)
    meta.groupby(["subject", "position", "label"]).size().rename("windows").to_csv(out / "coverage.csv")
    folds, confusion = [], []
    for subject in sorted(meta.subject.unique()):
        held = meta.subject == subject
        single, pooled = matched(meta, ~held, SEED)
        other = np.flatnonzero(~held)
        experiments = [
            ("matched", "pocket_axes", "axes", single, POSITIONS),
            *[("matched", name, name, pooled, POSITIONS) for name in MODEL_COLUMNS],
            *[("full", name, name, other, POSITIONS) for name in MODEL_COLUMNS],
        ]
        for pos in POSITIONS:
            ids = np.flatnonzero(~held & (meta.position != pos))
            experiments.extend(("unseen_position", name, name, ids, (pos,))
                               for name in MODEL_COLUMNS)
        for setting, model_name, name, train, positions in experiments:
            assert not held.iloc[train].any()
            model = fit(x, meta, train, name)
            for pos in positions:
                test = np.flatnonzero(held & (meta.position == pos))
                y = meta.label.iloc[test].to_numpy()
                pred = model.predict(x[test][:, MODEL_COLUMNS[name]])
                key = dict(setting=setting, model=model_name, subject=subject, position=pos)
                folds.append(dict(**key, train_windows=len(train), test_windows=len(test),
                                  **metrics(y, pred)))
                cm = confusion_matrix(y, pred, labels=LABELS)
                confusion.extend(dict(**key, actual=a, predicted=b, count=cm[i, j])
                                 for i, a in enumerate(LABELS) for j, b in enumerate(LABELS))
        print(f"Evaluated {subject}", flush=True)
    folds = pd.DataFrame(folds)
    folds.to_csv(out / "fold_scores.csv", index=False)
    fields = ["accuracy", "macro_f1", *[f"recall_{a}" for a in LABELS]]
    folds.groupby(["setting", "model", "position"], as_index=False)[fields].mean().to_csv(
        out / "summary.csv", index=False)
    pd.DataFrame(confusion).to_csv(out / "confusions.csv", index=False)
    deployment = {"window_samples": 150, "step_samples": 75, "sample_rate_hz": 50,
                  "participants": meta.subject.nunique(), "training_windows": len(meta),
                  "default": DEFAULT_MODEL, "models": {}}
    for name, cols in MODEL_COLUMNS.items():
        model = fit(x, meta, np.arange(len(meta)), name)
        path = out / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        t0 = perf_counter()
        for row in x[:100]:
            model.predict(row[cols][None, :])
        deployment["models"][name] = {"size_bytes": path.stat().st_size,
                                     "mean_model_ms": (perf_counter()-t0)*10}
    (out / "deployment.json").write_text(json.dumps(deployment, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.data, args.out)
