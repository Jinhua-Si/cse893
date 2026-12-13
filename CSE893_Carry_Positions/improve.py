"""Compare training sources and gait features with participant-disjoint tests."""
import argparse
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from external_eval import clips, EXTERNAL_LABELS, POSITIONS as UNIUD_POS
from final_train import feature_vector, metrics, MODEL_COLUMNS
from har import recording_windows, windows, LABELS, POSITIONS
from rich_features import gait_features, low_rate
from train import forest, load

SEED = 893
G = 9.80665
SOURCES = {
    "shoaib": ("shoaib",),
    "multi": ("shoaib", "hapt", "motionsense"),
    "plus_hapt": ("shoaib", "hapt"),
    "plus_motion": ("shoaib", "motionsense"),
}
HAPT_LABELS = {1: "walking", 2: "upstairs", 3: "downstairs",
               4: "stationary", 5: "stationary"}
MOTION_LABELS = {"wlk": "walking", "ups": "upstairs", "dws": "downstairs",
                 "sit": "stationary", "std": "stationary"}
VARIANTS = [
    ("rf_shoaib", "rf", "shoaib"),
    ("rf_multi", "rf", "multi"),
    ("boost_shoaib", "gait", "shoaib"),
    ("boost_multi", "gait", "multi"),
    ("boost_lowrate_shoaib", "lowrate", "shoaib"),
    ("boost_lowrate_multi", "lowrate", "multi"),
]


def extract(samples):
    # Keep exactly the same 45 columns for all Random Forest comparisons.
    legacy = feature_vector(samples)[MODEL_COLUMNS["axes_gravity"]]
    return np.r_[legacy, gait_features(samples), gait_features(low_rate(samples))]


def read_uci(root):
    raw = root / "RawData"
    labels = pd.read_csv(raw / "labels.txt", sep=r"\s+", header=None,
                         names=["exp", "subject", "activity", "start", "end"])
    for (experiment, subject), split in labels.groupby(["exp", "subject"]):
        acc = np.loadtxt(raw / f"acc_exp{experiment:02}_user{subject:02}.txt") * G
        for row in split.itertuples():
            if row.activity in HAPT_LABELS:
                yield str(subject), "waist", HAPT_LABELS[row.activity], acc[row.start-1:row.end]


def read_motion(root):
    columns = [f"{prefix}.{axis}" for prefix in ("gravity", "userAcceleration") for axis in "xyz"]
    for path in sorted(root.glob("*/sub_*.csv")):
        activity = path.parent.name.split("_")[0]
        if activity not in MOTION_LABELS:
            continue
        acc = pd.read_csv(path, usecols=columns)[columns].to_numpy()
        total = (acc[:, :3] + acc[:, 3:]) * G
        yield path.stem.split("_")[-1], "front_pocket", MOTION_LABELS[activity], total


def segments_to_features(segments):
    rows, vectors = [], []
    for subject, pos, label, samples in segments:
        for _, window in windows(samples):
            if np.isfinite(window).all():
                rows.append((str(subject), pos, label))
                vectors.append(extract(window))
    return pd.DataFrame(rows, columns=["subject", "position", "label"]), np.stack(vectors)


def collect(args):
    meta, x, _ = load(args.shoaib, extract, {"upsatirs": "upstairs"})
    datasets = {"shoaib": (meta[["subject", "position", "label"]], x)}
    datasets["hapt"] = segments_to_features(read_uci(args.hapt))
    datasets["motionsense"] = segments_to_features(read_motion(args.motionsense))
    rows, vectors = [], []
    for pos in UNIUD_POS:
        for subject, label, clip in clips(args.uniud, pos):
            for _, window in recording_windows(clip, min_hz=10):
                rows.append((str(subject), pos, label))
                vectors.append(extract(window))
    datasets["uniud"] = (pd.DataFrame(rows, columns=["subject", "position", "label"]),
                         np.stack(vectors))
    return datasets


def split_features(x, method):
    if method == "rf":
        return x[:, :45]
    size = (x.shape[1] - 45)//2
    return x[:, 45:45+size]


def train_model(datasets, sources, method, held_out=None):
    rows, arrays = [], []
    for source in SOURCES[sources]:
        df, x = datasets[source]
        keep = df.subject.ne(held_out) if source == "shoaib" and held_out is not None else np.ones(len(df), bool)
        rows.append(df.loc[keep].assign(domain=source))
        arrays.append(x[keep])
    meta = pd.concat(rows, ignore_index=True)
    x = np.vstack(arrays)
    weights = None
    if sources != "shoaib":
        # Each class contributes equally. Within a class, each dataset with
        # that class has equal weight. Cycling remains represented by Shoaib.
        group = meta.groupby(["label", "domain"]).label.transform("size")
        domains = meta.groupby("label").domain.transform("nunique")
        weights = 1 / (group.to_numpy() * domains.to_numpy())
        weights /= weights.mean()
    train_x = split_features(x, method)
    train_y = meta.label.to_numpy()
    if method == "rf":
        model = forest(SEED, 80)
    else:
        model = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=31,
            learning_rate=0.10, min_samples_leaf=24, l2_regularization=1.0,
            early_stopping=False, random_state=SEED)
        if method == "lowrate":
            size = train_x.shape[1]
            train_x = np.vstack([train_x, x[:, -size:]])
            train_y = np.tile(train_y, 2)
            weights = np.tile(weights, 2) if weights is not None else None
    model.fit(train_x, train_y, sample_weight=weights)
    return model


def add_scores(rows, preds, model, name, method, dataset, meta, x):
    pred = model.predict(split_features(x, method))
    for (subject, pos), group in meta.assign(predicted=pred).groupby(["subject", "position"]):
        y = group.label.to_numpy()
        labels = LABELS if dataset == "shoaib" else EXTERNAL_LABELS
        rows.append({"dataset": dataset, "model": name, "subject": subject, "position": pos,
                     "windows": len(y), **metrics(y, group.predicted.to_numpy(), labels)})
    preds.append(meta.assign(dataset=dataset, model=name, predicted=pred))


def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.cache and args.cache.is_file():
        datasets = joblib.load(args.cache)
    else:
        datasets = collect(args)
        if args.cache:
            joblib.dump(datasets, args.cache, compress=3)
    assert set(datasets) == {"shoaib", "hapt", "motionsense", "uniud"}
    expected = {"shoaib": 10, "hapt": 30, "motionsense": 24, "uniud": 10}
    counts = []
    for domain, (meta, x) in datasets.items():
        assert meta.subject.nunique() == expected[domain] and np.isfinite(x).all()
        df = meta.groupby(["position", "label"]).size().rename("windows").reset_index()
        counts.append(df.assign(dataset=domain, participants=meta.subject.nunique()))
    pd.concat(counts).to_csv(out / "coverage.csv", index=False)
    rows, predictions = [], []
    with threadpool_limits(limits=2):
        for name, method, source in VARIANTS:
            model = train_model(datasets, source, method)
            add_scores(rows, predictions, model, name, method, "uniud", *datasets["uniud"])
            joblib.dump(model, out / f"{name}.joblib", compress=3)
            meta, x = datasets["shoaib"]
            for subject in sorted(meta.subject.unique()):
                is_test = meta.subject.eq(subject)
                model = train_model(datasets, source, method, held_out=subject)
                add_scores(rows, predictions, model, name, method, "shoaib",
                           meta[is_test], x[is_test])
            print(f"Finished {name}", flush=True)
        for dataset, alternate in (("hapt", "plus_motion"), ("motionsense", "plus_hapt")):
            for name, method, source in [
                ("rf_shoaib", "rf", "shoaib"),
                ("boost_lowrate_shoaib", "lowrate", "shoaib"),
                ("boost_lowrate_other_source", "lowrate", alternate)]:
                assert dataset not in SOURCES[source]
                model = train_model(datasets, source, method)
                add_scores(rows, predictions, model, name, method, dataset, *datasets[dataset])
            print(f"Finished independent {dataset} check", flush=True)
    folds = pd.DataFrame(rows)
    pred = pd.concat(predictions, ignore_index=True)
    assert folds.groupby(["dataset", "subject", "position"]).windows.nunique().eq(1).all()
    summary = folds.groupby(["dataset", "position", "model"], as_index=False).mean(numeric_only=True)
    summary.to_csv(out/"summary.csv", index=False)
    folds.to_csv(out/"fold_scores.csv", index=False)
    pred.groupby(["dataset","model","subject","position","label","predicted"]).size().rename(
        "count").to_csv(out/"confusions.csv")
    protocol = {"variants": VARIANTS, "sources": SOURCES, "window": 150, "hop": 75,
                "seed": SEED, "uniud_in_training": False}
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    print(summary[["dataset", "position", "model", "macro_f1", "recall_walking"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("shoaib", "hapt", "motionsense", "uniud"):
        parser.add_argument(f"--{source}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, help="Optional trusted feature cache for reruns on the same data.")
    run(parser.parse_args())
