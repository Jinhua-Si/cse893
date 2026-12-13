"""Evaluate and train a placement-agnostic classifier with real bag recordings."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from external_eval import clips
from final_train import metrics
from har import LABELS, recording_windows
from improve import extract, split_features
from wrist_model import DOMAINS, train

ROOT = Path(__file__).resolve().parent
POSITIONS = {
    "backpack": "backpack", "handbag": "handbag", "hand": "hand",
    "hand_2": "hand", "upper_pocket": "upper_pocket",
    "upper_pocket_2": "upper_pocket", "pants_pocket": "pants_pocket",
    "pants_pocket_2": "pants_pocket",
}
ACTIVITIES = {
    "sitting": "stationary", "standing": "stationary", "walking": "walking",
    "upstairs": "upstairs", "downstairs": "downstairs",
}
AXES = ["accelerometerAcceleration" + axis for axis in "XYZ"]
DATASET = "self_phone"
CANDIDATE = "carry_universal"


def public_clips(root):
    for path in sorted(root.glob("participant_*/*/*/trial_*.csv")):
        subject, condition, activity = path.parts[-4:-1]
        if condition not in POSITIONS or activity not in ACTIVITIES:
            continue
        data = pd.read_csv(path, usecols=["elapsedMillis", *AXES])
        data = data.drop_duplicates("elapsedMillis")
        if not data.elapsedMillis.is_monotonic_increasing:
            raise ValueError(f"Non-monotonic timestamps in {path.relative_to(root)}")
        data["elapsedMillis"] /= 1_000
        yield subject, POSITIONS[condition], ACTIVITIES[activity], path.relative_to(root), data


def window_features(recordings):
    rows, vectors = [], []
    for subject, position, label, trial, frame in recordings:
        for end, window in recording_windows(frame, min_hz=10):
            rows.append((str(subject), position, label, str(trial), end))
            vectors.append(extract(window))
    if not vectors:
        raise ValueError("No usable windows. Check the dataset directory.")
    meta = pd.DataFrame(rows, columns=["subject", "position", "label", "trial", "end_s"])
    return meta, np.stack(vectors)


def assign_folds(meta):
    # Each bag participant has a different fold, and all positions for a person
    # stay together. Spread the other people deterministically across the folds.
    bag_users = sorted(meta.loc[meta.position.eq("backpack"), "subject"].unique())
    remaining = sorted(set(meta.subject) - set(bag_users))
    if len(bag_users) < 2:
        raise ValueError("At least two backpack participants are required.")
    return {s: i % len(bag_users) + 1 for i, s in enumerate(bag_users + remaining)}


def score(model, name, dataset, meta, features):
    pred = model.predict(split_features(features, "gait"))
    for (subject, position), group in meta.assign(predicted=pred).groupby(["subject", "position"]):
        y, estimate = group.label.to_numpy(), group.predicted.to_numpy()
        active = tuple(label for label in LABELS if label in set(y))
        yield dict(dataset=dataset, model=name, subject=subject, position=position,
                   windows=len(group), scored_classes="|".join(active),
                   **metrics(y, estimate, active))


def main(args):
    results = ROOT / "results"
    data = {name: value for name, value in joblib.load(args.base_cache).items()
            if name in {*DOMAINS, "uniud"}}
    data["hhar"] = joblib.load(args.hhar_cache)
    data["pamap"] = joblib.load(args.pamap_cache)
    arm = ((subject, "arm", label, "", frame) for subject, label, frame in clips(args.uniud, "arm"))
    arm_meta, arm_features = window_features(arm)
    pocket_wrist, pocket_wrist_features = data["uniud"]
    data["uniud"] = (pd.concat([pocket_wrist, arm_meta], ignore_index=True),
                    np.vstack([pocket_wrist_features, arm_features]))
    meta, x = window_features(public_clips(args.self_phone))
    data[DATASET] = (meta, x)
    folds = meta.subject.map(assign_folds(meta))
    meta.assign(fold=folds).groupby(["fold", "subject", "position", "label"]).agg(
        windows=("label", "size"), trials=("trial", "nunique")).reset_index().to_csv(
            results / "coverage.csv", index=False)
    old = joblib.load(results / "guarded_universal.joblib")
    rows = []
    with threadpool_limits(limits=2):
        control = train(data, DOMAINS, hierarchical=False)
        rows.extend(score(old, "guarded_universal", DATASET, meta, x))
        rows.extend(score(control, "matched_no_carry", DATASET, meta, x))
        for fold in sorted(folds.unique()):
            test = folds.eq(fold)
            fit_data = dict(data, **{DATASET: (meta[~test], x[~test])})
            assert set(meta.loc[~test, "subject"]).isdisjoint(meta.loc[test, "subject"])
            model = train(fit_data, (*DOMAINS, DATASET), hierarchical=False)
            rows.extend(score(model, CANDIDATE, DATASET, meta[test], x[test]))
            print(f"Completed carry fold {fold}", flush=True)
        model = train(data, (*DOMAINS, DATASET), hierarchical=False)
        joblib.dump(model, results / f"{CANDIDATE}.joblib", compress=3)
        for dataset in ("uniud", "pamap"):
            for name, candidate in [("guarded_universal", old), ("matched_no_carry", control), (CANDIDATE, model)]:
                rows.extend(score(candidate, name, dataset, *data[dataset]))

    scores = pd.DataFrame(rows)
    paired = scores.groupby(["dataset", "subject", "position"])
    assert paired.size().eq(3).all() and paired.windows.nunique().eq(1).all()
    scores.to_csv(results / "carry_folds.csv", index=False)
    aggregate = {k: (k, "mean") for k in scores if k.startswith("recall_")}
    summary = scores.groupby(["dataset", "position", "model"], as_index=False).agg(
        participants=("subject", "nunique"), windows=("windows", "sum"),
        accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"), **aggregate)
    summary.to_csv(results / "carry_summary.csv", index=False)
    print(summary.iloc[:, :7].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("self-phone", "uniud", "base-cache", "hhar-cache", "pamap-cache"):
        parser.add_argument(f"--{source}", type=Path, required=True)
    main(parser.parse_args())
