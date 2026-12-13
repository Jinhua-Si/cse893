"""Test models specialized to the wrist when the recording placement is known."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from wrist_model import DOMAINS, ProbabilityBlend, train
from wrist_study import add_scores, data_for


def run(args):
    data = data_for(args)
    meta, x = data["shoaib"]
    wrist = meta.position.eq("wrist")
    wrist_data = dict(data, shoaib=(meta[wrist], x[wrist]))
    datasets = DOMAINS[:-1]
    records, cms = [], []
    with threadpool_limits(limits=2):
        for subject in [None, *sorted(meta.subject.unique())]:
            split = ("shoaib", subject) if subject is not None else None
            if args.control:
                models = {"wrist_shoaib_only": train(wrist_data, ("shoaib",), False, split)}
            else:
                baseline = (joblib.load(args.out / "boost_lowrate_multi.joblib") if split is None
                            else train(data, datasets, hierarchical=False, held_out=split))
                models = train_experts(wrist_data, baseline, held_out=split)
            for label, model in models.items():
                if split is None:
                    joblib.dump(model, args.out / f"{label}.joblib", compress=3)
                    for dataset in ("uniud", "pamap"):
                        test_meta, feat = data[dataset]
                        test = test_meta.position.eq("wrist")
                        add_scores(records, cms, model, label, dataset, test_meta[test], feat[test],
                                   four_class=dataset == "uniud")
                else:
                    test = wrist & meta.subject.eq(subject)
                    add_scores(records, cms, model, label, "shoaib", meta[test], x[test],
                               four_class=False)
            print(f"Evaluated wrist model for {subject or 'external data'}", flush=True)
    f = pd.DataFrame(records)
    prefix = "control" if args.control else "expert"
    f.to_csv(args.out / f"{prefix}_folds.csv", index=False)
    pd.concat(cms).to_csv(args.out / f"{prefix}_confusions.csv", index=False)
    table = f.groupby(["dataset", "model", "position"], as_index=False).mean(numeric_only=True)
    table.to_csv(args.out / f"{prefix}_summary.csv", index=False)
    print(table[["dataset", "model", "macro_f1", "recall_walking", "recall_upstairs"]]
          .round(4).to_string(index=False))


def train_experts(data, reference, held_out=None):
    specialist = train(data, ("shoaib", "hhar"), hierarchical=False, held_out=held_out)
    return {"wrist_expert": specialist,
            "wrist_expert_blend": ProbabilityBlend(reference, specialist)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for src in ("shoaib", "hapt", "motionsense", "uniud", "hhar", "pamap"):
        p.add_argument(f"--{src}", type=Path, required=True)
    p.add_argument("--base-cache", type=Path)
    p.add_argument("--wearable-cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--control", action="store_true", help="Train only on Shoaib wrist data.")
    run(p.parse_args())
