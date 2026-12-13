"""Run participant-disjoint evaluation and fit the dashboard model."""
import argparse
import csv
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from har import ACTIVITY, LABELS, POSITIONS, HZ, WINDOW, features, windows

MODES = {"single_axis": slice(0, 27), "pooled_axis": slice(0, 27),
         "pooled_magnitude": slice(27, 36)}


def load(root, extract=features, label_aliases=None, window=WINDOW):
    rows, vectors, audits = [], [], []
    paths = sorted(root.rglob("Participant_*.csv"))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Point --data to one extracted Shoaib dataset.")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            groups, header = next(reader), next(reader)
        offsets = {p: [s.strip().lower() for s in groups].index(p) for p in POSITIONS}
        for offset in offsets.values():
            if header[offset + 1:offset + 4] != ["Ax", "Ay", "Az"]:
                raise ValueError(f"Unexpected acceleration columns in {path}")
        data = pd.read_csv(path, skiprows=2, header=None, low_memory=False)
        if data.shape[1] != len(header):
            raise ValueError(f"Unexpected row width in {path}")
        raw = data.iloc[:, -1].fillna("").astype(str).str.strip().str.lower().to_numpy()
        if label_aliases:
            raw = np.array([label_aliases.get(label, label) for label in raw])
        for position, offset in offsets.items():
            xyz = data.iloc[:, offset+1:offset+4].apply(pd.to_numeric, errors="coerce").to_numpy()
            stamp = pd.to_numeric(data.iloc[:, offset], errors="coerce").to_numpy()
            valid = np.isfinite(xyz).all(axis=1) & np.isfinite(stamp) & np.isin(raw, list(ACTIVITY))
            # Timestamp values are rounded in the public CSV. Only count
            # duplicates/reversals; do not infer missing samples from their deltas.
            audits.append(dict(subject=path.stem, position=position, rows=len(data),
                               unusable_rows=int((~valid).sum()),
                               duplicate_timestamps=int((np.diff(stamp) == 0).sum()),
                               reversed_timestamps=int((np.diff(stamp) < 0).sum())))
            cuts = np.flatnonzero((raw[1:] != raw[:-1]) | ~valid[1:] | ~valid[:-1]) + 1
            bounds = np.r_[0, cuts, len(raw)]
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                if hi-lo < window or not valid[lo]:
                    continue
                for start, x in windows(xyz[lo:hi], size=window):
                    rows.append((path.stem, position, raw[lo], ACTIVITY[raw[lo]], (lo+start)/HZ))
                    vectors.append(extract(x))
        print(f"Loaded {path.stem}", flush=True)
    meta = pd.DataFrame(rows, columns=["subject", "position", "raw", "label", "start_s"])
    if meta.empty or meta.subject.nunique() < 3 or set(meta.label) != set(LABELS):
        raise ValueError("Expected at least three participants and all five activities.")
    return meta, np.stack(vectors), pd.DataFrame(audits)


def forest(seed, trees):
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=2,
                                  max_depth=16, random_state=seed, n_jobs=1)


def matched(meta, train, seed):
    """Match total windows within each participant/activity stratum."""
    rng = np.random.default_rng(seed)
    single, pooled = [], []
    for _, group in meta.loc[train].groupby(["subject", "raw"]):
        by_pos = [group.index[group.position == p].to_numpy() for p in POSITIONS]
        # Round down to give each pooled position equal representation.
        n = min(map(len, by_pos)) // len(POSITIONS)
        if n:
            single.extend(rng.choice(by_pos[0], n * len(POSITIONS), replace=False))
            for ids in by_pos:
                pooled.extend(rng.choice(ids, n, replace=False))
    return single, pooled


def fit(x, meta, idx, mode, seed, trees):
    y = meta.label.loc[idx]
    if set(y) != set(LABELS):
        raise ValueError(f"{mode}: training split lacks one or more activities.")
    return forest(seed, trees).fit(x[idx, MODES[mode]], y)


def run(root, out, seed, trees):
    meta, x, audit = load(root)
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / "input_audit.csv", index=False)
    scores, preds = [], []
    for subject in sorted(meta.subject.unique()):
        test = meta.subject == subject
        single, pooled = matched(meta, ~test, seed)
        setups = [(m, single if m == "single_axis" else pooled, POSITIONS, "loso") for m in MODES]
        for pos in POSITIONS:
            ids = meta.index[~test & (meta.position != pos)].to_numpy()
            setups.extend((m, ids, (pos,), "unseen_placement")
                          for m in ("pooled_axis", "pooled_magnitude"))
        for mode, train, positions, protocol in setups:
            model = fit(x, meta, train, mode, seed, trees)
            for pos in positions:
                ids = meta.index[test & (meta.position == pos)].to_numpy()
                if not len(ids):
                    raise ValueError(f"No test windows: {subject}/{pos}")
                xx = x[ids, MODES[mode]]
                t0 = time.perf_counter()
                pred = model.predict(xx)
                ms = (time.perf_counter() - t0) * 1000 / len(ids)
                y = meta.label.loc[ids]
                scores.append(dict(protocol=protocol, subject=subject, model=mode, position=pos,
                                   n_train=len(train), n_test=len(ids),
                                   accuracy=accuracy_score(y, pred),
                                   macro_f1=f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
                                   batch_ms_per_window=ms))
                preds.append(meta.loc[ids].assign(predicted=pred, model=mode, protocol=protocol))
        print(f"Evaluated {subject}", flush=True)
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "fold_scores.csv", index=False)
    summary = scores.groupby(["protocol", "model", "position"], as_index=False)[
        ["accuracy", "macro_f1", "batch_ms_per_window"]].mean()
    summary.to_csv(out / "summary.csv", index=False)
    p = pd.concat(preds, ignore_index=True)
    p.to_csv(out / "predictions.csv", index=False)
    matrices = []
    for keys, group in p.groupby(["protocol", "model", "position"]):
        cm = confusion_matrix(group.label, group.predicted, labels=LABELS)
        matrices += [(*keys, a, b, int(cm[i, j])) for i, a in enumerate(LABELS)
                     for j, b in enumerate(LABELS)]
    pd.DataFrame(matrices, columns=["protocol", "model", "position", "actual", "predicted", "count"]
                 ).to_csv(out / "confusions.csv", index=False)
    # Deployment model chosen in advance, not selected on outer test scores.
    mode = "pooled_magnitude"
    model = fit(x, meta, meta.index.to_numpy(), mode, seed, trees)
    path = out / "model.joblib"
    joblib.dump({"model": model, "mode": mode}, path, compress=3)
    t0 = time.perf_counter()
    for row in x[:100]:
        model.predict(row[None, MODES[mode]])
    elapsed = (time.perf_counter() - t0) * 1000 / len(x[:100])
    (out / "deployment.txt").write_text(
        f"model={mode}\nbytes={path.stat().st_size}\n"
        f"mean_single_window_model_ms={elapsed:.3f}\n"
        f"subjects={meta.subject.nunique()}\nwindows={len(meta)}\nseed={seed}\ntrees={trees}\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=893)
    parser.add_argument("--trees", type=int, default=80)
    args = parser.parse_args()
    run(args.data, args.out, args.seed, args.trees)
