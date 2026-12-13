"""Evaluate the confidence threshold introduced after inspecting the initial transfer results."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from universal_model import ConservativeWristBlend, fit_placement_gate
from universal_study import score_models
from wrist_model import DOMAINS, train
from wrist_study import data_for


def run(args):
    datasets = data_for(args)
    out = args.out
    rows, cms, gates = [], [], []
    meta, x = datasets["shoaib"]
    wrist = meta.position.eq("wrist")
    wrist_data = dict(datasets, shoaib=(meta[wrist], x[wrist]))
    with threadpool_limits(limits=2):
        base = joblib.load(out / "boost_lowrate_multi.joblib")
        specialist = joblib.load(out / "wrist_expert.joblib")
        multi_gate = joblib.load(out / "automatic_multi_gate.joblib").gate
        model = ConservativeWristBlend(base, specialist, multi_gate)
        joblib.dump(model, out/"guarded_universal.joblib", compress=3)
        for domain in ("uniud", "pamap"):
            score_models(rows, cms, gates, domain, *datasets[domain], {"guarded_universal": model})
        for subject in sorted(meta.subject.unique()):
            split = ("shoaib", subject)
            base = train(datasets, DOMAINS[:-1], hierarchical=False, held_out=split)
            specialist = train(wrist_data, ("shoaib", "hhar"), hierarchical=False, held_out=split)
            gate = fit_placement_gate(datasets, DOMAINS, held_out=subject)
            keep = meta.subject.eq(subject)
            model = ConservativeWristBlend(base, specialist, gate)
            score_models(rows, cms, gates, "shoaib", meta[keep], x[keep], {"guarded_universal": model})
            print(f"Evaluated {subject}", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(out/"guarded_folds.csv", index=False)
    pd.concat(cms).to_csv(out/"guarded_confusions.csv", index=False)
    route = pd.DataFrame(gates)
    route.to_csv(out/"guarded_gate_folds.csv", index=False)
    print(folds.groupby(["dataset","position"])[["macro_f1","recall_walking"]].mean().round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for source in ("shoaib", "hapt", "motionsense", "uniud", "hhar", "pamap"):
        p.add_argument(f"--{source}", type=Path, required=True)
    p.add_argument("--base-cache", type=Path)
    p.add_argument("--wearable-cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    run(p.parse_args())
