"""Fit fixed classical baselines on the carrying-position study's data and folds."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY = HERE.parent / "CSE893_Carry_Positions"
sys.path.insert(0, str(DEFAULT_STUDY))
from carry_study import CANDIDATE, DATASET, assign_folds, public_clips, window_features
from external_eval import clips
from final_train import metrics
from har import LABELS
from improve import extract, split_features
from shl_bag_eval import sampled_windows
from train import forest
from wrist_model import DOMAINS


def baseline_data(data):
    frames, features = [], []
    for domain in (*DOMAINS, DATASET):
        meta, x = data[domain]
        frames.append(meta.assign(domain=domain))
        features.append(x)
    table = pd.concat(frames, ignore_index=True)
    x = np.vstack(features)
    group_size = table.groupby(["label", "domain"]).label.transform("size")
    class_domains = table.groupby("label").domain.transform("nunique")
    weights = 1 / (group_size.to_numpy() * class_domains.to_numpy())
    weights /= weights.mean()
    gait = split_features(x, "gait")
    augmented = x[:, -gait.shape[1]:]
    return x[:, :45], np.vstack([gait, augmented]), table.label.to_numpy(), weights


def fit_and_predict(data, tests):
    basic, gait, y, weights = baseline_data(data)
    y_both, w_both = np.tile(y, 2), np.tile(weights, 2)
    scaler = StandardScaler().fit(gait, sample_weight=w_both)
    models = {
        "majority": (DummyClassifier(strategy="most_frequent").fit(basic[:, :1], y),
                     lambda x: x[:, :1]),
        "rf_basic": (forest(893, 80).fit(basic, y, sample_weight=weights),
                     lambda x: x[:, :45]),
        "logistic_gait": (LogisticRegression(C=1, max_iter=1000).fit(
            scaler.transform(gait), y_both, sample_weight=w_both),
            lambda x: scaler.transform(split_features(x, "gait"))),
        "rf_gait": (forest(893, 80).fit(gait, y_both, sample_weight=w_both),
                    lambda x: split_features(x, "gait")),
    }
    for dataset, (meta, x) in tests.items():
        for name, (model, transform) in models.items():
            for (subject, position), group in meta.assign(predicted=model.predict(transform(x))).groupby(
                    ["subject", "position"]):
                actual = group.label.to_numpy()
                active = [label for label in LABELS if (actual == label).any()]
                yield dict(dataset=dataset, subject=subject, position=position, model=name,
                           windows=len(group), scored_classes="|".join(active),
                           **metrics(actual, group.predicted.to_numpy(), active))


def external(data, args):
    meta, x = data["uniud"]
    arm = ((subject, "arm", label, "", frame) for subject, label, frame in clips(args.uniud, "arm"))
    arm_meta, arm_x = window_features(arm)
    exams = {"uniud": (pd.concat([meta, arm_meta], ignore_index=True), np.vstack([x, arm_x])),
             "pamap": joblib.load(args.pamap_cache)}
    shl_meta, shl_x = [], []
    for path in sorted(args.shl.glob("User*/*/Bag_Motion.txt")):
        for label, samples in sampled_windows(path.parent, 300):
            shl_meta.append((path.parts[-3], "bag", label))
            shl_x.append(extract(samples))
    exams["shl_preview"] = (pd.DataFrame(shl_meta, columns=["subject", "position", "label"]),
                            np.stack(shl_x))
    return exams


def main(args):
    data = joblib.load(args.base_cache)
    data["hhar"] = joblib.load(args.hhar_cache)
    meta, x = window_features(public_clips(args.self_phone))
    folds = meta.subject.map(assign_folds(meta))
    rows = []
    with threadpool_limits(limits=2):
        for fold in sorted(folds.unique()):
            test = folds.eq(fold)
            train = meta[~test]
            assert set(train.subject).isdisjoint(meta.loc[test, "subject"])
            fit_data = dict(data, **{DATASET: (train, x[~test])})
            rows.extend(fit_and_predict(fit_data, {DATASET: (meta[test], x[test])}))
            print(f"Finished Self Phone fold {fold}", flush=True)
        data[DATASET] = (meta, x)
        rows.extend(fit_and_predict(data, external(data, args)))
    scored = pd.DataFrame(rows)
    reference = pd.concat([pd.read_csv(DEFAULT_STUDY / "results" / name)
                           for name in ("carry_folds.csv", "shl_bag_folds.csv")], ignore_index=True)
    # Prior SHL uses its own display order for the same activity set.
    reference = reference[reference.model.eq(CANDIDATE)].copy()
    keys = ["dataset", "position", "subject"]
    base = reference.set_index(keys).windows.sort_index()
    for name, group in scored.groupby("model"):
        pd.testing.assert_series_equal(group.set_index(keys).windows.sort_index(), base)
    all_scores = pd.concat([scored, reference], ignore_index=True)
    recalls = {c: (c, "mean") for c in scored if c.startswith("recall_")}
    summary = all_scores.groupby(["dataset", "position", "model"], as_index=False).agg(
        participants=("subject", "nunique"), windows=("windows", "sum"),
        accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"), **recalls)
    all_scores.to_csv(HERE / "baseline_folds.csv", index=False)
    summary.to_csv(HERE / "baseline_summary.csv", index=False)
    for metric in ("accuracy", "macro_f1"):
        print(summary.pivot(index=["dataset", "position"], columns="model", values=metric).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-cache", "hhar-cache", "pamap-cache", "self-phone", "uniud", "shl"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    main(parser.parse_args())
