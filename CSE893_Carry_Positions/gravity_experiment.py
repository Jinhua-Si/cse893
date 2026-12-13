"""Paired LOSO ablation: axes vs axes plus estimated gravity-frame features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from har import LABELS, POSITIONS, FILTER, features, signal_stats, sosfiltfilt
from train import forest, load, matched

METRICS = ("macro_f1", "walking", "upstairs", "downstairs")


def augmented(x):
    # The window mean approximates gravity when sustained movement is small.
    # Dynamic acceleration is relative to that mean, not a measured gravity signal.
    g = x.mean(axis=0)
    norm = np.linalg.norm(g)
    unit = g / norm if norm > 1e-6 else np.zeros(3)
    dynamic = x - g
    vertical = dynamic @ unit
    horizontal = np.linalg.norm(dynamic - vertical[:, None] * unit, axis=1)
    extra = signal_stats(sosfiltfilt(FILTER, np.column_stack([vertical, horizontal]), axis=0))
    return np.r_[features(x)[:27], extra]


def evaluate(data, out, reference, fix_label=False):
    meta, x, _ = load(data, augmented, {"upsatirs": "upstairs"} if fix_label else None)
    old = None if fix_label else pd.read_csv(reference)
    if old is not None:
        old = old[(old.protocol == "loso") & (old.model == "pooled_axis")]
    records, errors = [], []
    for subject in sorted(meta.subject.unique()):
        test = meta.subject == subject
        _, ids = matched(meta, ~test, 893)
        for name, n_features in (("axes", 27), ("axes_plus_gravity", 45)):
            model = forest(893, 80).fit(x[ids, :n_features], meta.label.loc[ids])
            for pos in POSITIONS:
                idx = meta.index[test & (meta.position == pos)]
                y = meta.label.loc[idx].to_numpy()
                pred = model.predict(x[idx, :n_features])
                score = f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
                if name == "axes" and old is not None:
                    expected = old[(old.subject == subject) & (old.position == pos)].iloc[0]
                    assert len(ids) == expected.n_train and len(y) == expected.n_test
                    assert np.isclose(score, expected.macro_f1, atol=1e-12, rtol=0)
                row = dict(subject=subject, position=pos, model=name, n_train=len(ids),
                           n_test=len(y), macro_f1=score)
                for a in METRICS[1:]:
                    mask = y == a
                    row[a] = (pred[mask] == a).mean() if mask.any() else np.nan
                records.append(row)
                errors.extend((subject, pos, name, a, b, int(((y == a) & (pred == b)).sum()))
                              for a in LABELS for b in LABELS)
        print(f"Evaluated {subject}", flush=True)
    folds = pd.DataFrame(records)
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "fold_scores.csv", index=False)
    pd.DataFrame(errors, columns=["subject", "position", "model", "actual", "predicted", "count"]
                 ).to_csv(out / "confusions.csv", index=False)
    summarize(folds, out)


def summarize(folds, out):
    rng = np.random.default_rng(893)
    summary = []
    for pos, group in folds.groupby("position"):
        for metric in METRICS:
            paired = group.pivot(index="subject", columns="model", values=metric).dropna()
            delta = paired["axes_plus_gravity"] - paired["axes"]
            idx = rng.integers(len(delta), size=(10000, len(delta)))
            lo, hi = np.quantile(delta.to_numpy()[idx].mean(axis=1), [.025, .975])
            summary.append(dict(position=pos, metric=metric, axes=paired["axes"].mean(),
                                axes_plus_gravity=paired["axes_plus_gravity"].mean(),
                                delta=delta.mean(), subjects=len(delta), improved=int((delta > 0).sum()),
                                ci_low=lo, ci_high=hi))
    results = pd.DataFrame(summary)
    results.to_csv(out / "summary.csv", index=False)
    print(results.to_string(index=False, float_format=lambda n: f"{n:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("gravity_results"))
    parser.add_argument("--reference", type=Path, default=Path("results/fold_scores.csv"))
    parser.add_argument("--fix-label", action="store_true", help="Normalize the raw upsatirs typo.")
    args = parser.parse_args()
    evaluate(args.data, args.out, args.reference, args.fix_label)
