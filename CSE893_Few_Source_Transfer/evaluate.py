"""Train on two or three datasets and evaluate on entire unseen datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "CSE893_Carry_Positions"
sys.path.insert(0, str(STUDY))
from carry_study import DATASET, public_clips, score, window_features
from external_eval import clips
from har import LABELS
from improve import extract
from shl_bag_eval import sampled_windows
from wrist_model import DOMAINS, train

SOURCES = (*DOMAINS, DATASET)
SAVED_MODELS = (
    ("shoaib", DATASET),
    ("shoaib", "hapt", "hhar"),
    ("shoaib", "hhar", DATASET),
)
TARGETS = ("uniud", "pamap", "shl_preview")


def load_datasets(args):
    datasets = joblib.load(args.base_cache)
    for name in ("hhar", "pamap"):
        datasets[name] = joblib.load(args.wearable_cache / f"{name}.joblib")
    datasets[DATASET] = window_features(public_clips(args.self_phone))
    uniud_root = args.uniud
    arm = ((subject, "arm", label, "", frame)
           for subject, label, frame in clips(uniud_root, "arm"))
    arm_meta, arm_features = window_features(arm)
    meta, features = datasets["uniud"]
    datasets["uniud"] = (
        pd.concat([meta, arm_meta], ignore_index=True),
        np.vstack([features, arm_features]),
    )

    shl = args.shl
    shl_rows, shl_features = [], []
    for path in sorted(shl.glob("User*/*/Bag_Motion.txt")):
        for label, samples in sampled_windows(path.parent, 300):
            shl_rows.append((path.parts[-3], "bag", label))
            shl_features.append(extract(samples))
    datasets["shl_preview"] = (
        pd.DataFrame(shl_rows, columns=["subject", "position", "label"]),
        np.stack(shl_features),
    )
    return datasets


def score_targets(model, sources, datasets):
    model_name = "+".join(sources)
    for dataset in TARGETS:
        assert dataset not in sources
        yield from score(model, model_name, dataset, *datasets[dataset])


def summarize(results):
    results = results.copy()
    results["source_count"] = results.model.str.count(r"\+") + 1
    recalls = {name: (name, "mean") for name in results if name.startswith("recall_")}
    summary = results.groupby(
        ["source_count", "model", "dataset", "position"], as_index=False
    ).agg(participants=("subject", "nunique"), windows=("windows", "sum"),
          accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"), **recalls)
    return results, summary


def verify_reference_windows(results):
    references = [
        pd.read_csv(STUDY / "results" / file)
        for file in ("carry_folds.csv", "shl_bag_folds.csv")
    ]
    expected = pd.concat(references, ignore_index=True)
    expected = expected.loc[
        expected.model.eq("carry_universal") & expected.dataset.isin(TARGETS)
    ]
    keys = ["dataset", "position", "subject"]
    expected = expected.set_index(keys).sort_index()
    for _, scores in results.groupby("model"):
        pd.testing.assert_series_equal(
            scores.set_index(keys).windows.sort_index(), expected.windows)
    full = results.loc[results.model.eq("+".join(SOURCES))].set_index(keys).sort_index()
    for col in ("accuracy", "macro_f1", "recall_walking"):
        np.testing.assert_allclose(full[col], expected[col], atol=1e-12, equal_nan=True)


def main(args):
    with threadpool_limits(limits=2):
        datasets = load_datasets(args)
        print("Prepared datasets:", {name: len(meta) for name, (meta, _) in datasets.items()}, flush=True)
        source_labels = {name: set(datasets[name][0].label) for name in SOURCES}
        configurations = {
            sources: set().union(*(source_labels[name] for name in sources))
            for size in (2, 3)
            for sources in combinations(SOURCES, size)
        }
        eligible = [sources for sources, labels in configurations.items() if labels == set(LABELS)]
        pd.DataFrame([
            dict(model="+".join(sources), source_count=len(sources),
                 original_train_windows=sum(len(datasets[name][0]) for name in sources),
                 missing_labels="|".join(sorted(set(LABELS) - labels)),
                 evaluated=labels == set(LABELS))
            for sources, labels in {**configurations, SOURCES: set(LABELS)}.items()
        ]).to_csv(HERE / "training_configurations.csv", index=False)

        def run(sources):
            model = train(datasets, sources, hierarchical=False)
            rows = list(score_targets(model, sources, datasets))
            if sources in SAVED_MODELS:
                joblib.dump(model, HERE / ("+".join(sources) + ".joblib"), compress=3)
            print(f"Finished {'+'.join(sources)} ({len(rows)} participant-position scores)", flush=True)
            return rows

        full = joblib.load(STUDY / "results" / "carry_universal.joblib")
        results = list(score_targets(full, SOURCES, datasets))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(run, eligible):
                results.extend(rows)

    results, summary = summarize(pd.DataFrame(results))
    verify_reference_windows(results)
    results.to_csv(HERE / "participant_results.csv", index=False)
    summary.to_csv(HERE / "summary.csv", index=False)
    print(f"Verified checkpoint reference and test coverage. Wrote {len(summary)} summary rows.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-cache", "wearable-cache", "self-phone", "uniud", "shl"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    main(args)
