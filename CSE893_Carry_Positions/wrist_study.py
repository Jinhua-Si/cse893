"""Compare wrist training and a hierarchical classifier on fixed test splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from external_eval import EXTERNAL_LABELS
from final_train import metrics
from har import LABELS
from improve import split_features, collect
from wrist_data import features_from, hhar_windows, pamap_windows
from wrist_model import DOMAINS, ProbabilityBlend, train

CONFIGS = {
    "v2_flat": (DOMAINS[:-1], False),
    "v2_hierarchy": (DOMAINS[:-1], True),
    "hhar_flat": (DOMAINS, False),
    "hhar_hierarchy": (DOMAINS, True),
}


def add_scores(record, confusions, model, variant, name, meta, x, four_class):
    predictions = model.predict(split_features(x, "gait"))
    for (subject, pos), g in meta.assign(predicted=predictions).groupby(["subject", "position"]):
        active = EXTERNAL_LABELS if four_class else tuple(a for a in LABELS if a in set(g.label))
        values = metrics(g.label.to_numpy(), g.predicted.to_numpy(), active)
        count = g.groupby(["label", "predicted"]).size().rename("count").reset_index()
        confusions.append(count.assign(dataset=name, model=variant, subject=subject, position=pos))
        record.append(dict(dataset=name, model=variant, subject=subject, position=pos,
                           windows=len(g), scored_classes="|".join(active), **values))


def data_for(args):
    if args.base_cache and args.base_cache.is_file():
        base = joblib.load(args.base_cache)
    else:
        base = collect(args)
        if args.base_cache:
            joblib.dump(base, args.base_cache, compress=3)
    for name, read, source in [("hhar", hhar_windows, args.hhar),
                                ("pamap", pamap_windows, args.pamap)]:
        cache = (args.wearable_cache / f"{name}.joblib") if args.wearable_cache else None
        if cache and cache.is_file():
            base[name] = joblib.load(cache)
        else:
            base[name] = features_from(read(source))
            if cache:
                cache.parent.mkdir(exist_ok=True, parents=True)
                joblib.dump(base[name], cache, compress=3)
        print(name, len(base[name][0]), base[name][0].subject.nunique(), flush=True)
    return base


def fit_set(datasets, held_out=None):
    models = {}
    for name, (domains, hierarchical) in CONFIGS.items():
        assert not set(domains) & {"uniud", "pamap"}
        models[name] = train(datasets, domains, hierarchical, held_out)
    models["hhar_blend"] = ProbabilityBlend(models["v2_flat"], models["hhar_flat"])
    return models


def run(args):
    datasets = data_for(args)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    counts = []
    for dataset, (meta, x) in datasets.items():
        assert len(meta) == len(x) and np.isfinite(x).all()
        counts.append(meta.groupby(["position", "label"]).size().rename("windows")
                      .reset_index().assign(dataset=dataset, participants=meta.subject.nunique()))
    pd.concat(counts).to_csv(out / "coverage.csv", index=False)

    records, confusions = [], []
    with threadpool_limits(limits=2):
        models = fit_set(datasets)
        baseline_path = out / "boost_lowrate_multi.joblib"
        if baseline_path.is_file():
            previous = joblib.load(baseline_path)
            features = split_features(datasets["uniud"][1], "gait")
            np.testing.assert_array_equal(models["v2_flat"].predict(features), previous.predict(features))
        else:
            joblib.dump(models["v2_flat"], baseline_path, compress=3)
        for name, model in models.items():
            if name != "v2_flat":
                joblib.dump(model, out / f"{name}.joblib", compress=3)
            for external in ("uniud", "pamap"):
                add_scores(records, confusions, model, name, external, *datasets[external],
                           four_class=external == "uniud")
        meta, x = datasets["shoaib"]
        for subject in sorted(meta.subject.unique()):
            keep = meta.subject.eq(subject)
            for name, model in fit_set(datasets, held_out=("shoaib", subject)).items():
                add_scores(records, confusions, model, name, "shoaib", meta[keep],
                           x[keep], four_class=False)
            print(f"Evaluated {subject}", flush=True)

    folds = pd.DataFrame(records)
    groups = ["dataset", "subject", "position"]
    assert folds.groupby(groups).windows.nunique().eq(1).all()
    assert folds.groupby(groups).scored_classes.nunique().eq(1).all()
    folds.to_csv(out / "fold_scores.csv", index=False)
    summary = folds.groupby(["dataset", "model", "position"], as_index=False).mean(numeric_only=True)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(confusions).to_csv(out / "confusions.csv", index=False)
    protocol = {"domain_order": DOMAINS, "configurations": CONFIGS, "seed": 893,
                "external_only": ["uniud", "pamap"], "window_samples": 150,
                "variants_rate_augmented": True,
                "hhar_blend": "equal-weight probability mean of v2_flat and hhar_flat"}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    print(summary[["dataset", "model", "position", "macro_f1", "recall_walking"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for src in ("shoaib", "hapt", "motionsense", "uniud", "hhar", "pamap"):
        parser.add_argument(f"--{src}", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path)
    parser.add_argument("--wearable-cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    run(parser.parse_args())
