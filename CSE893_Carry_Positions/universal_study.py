"""Paired comparisons of automatic and placement-specific activity recognition."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from improve import split_features
from universal_model import AutomaticWristBlend, fit_placement_gate, fit_weighted_booster
from wrist_model import DOMAINS, train
from wrist_study import add_scores, data_for

BASE = "previous_universal"
SPECIALIST = "wrist_expert"
CANDIDATES = ("balanced_universal", "automatic_shoaib_gate", "automatic_multi_gate")


def fit_models(data, baseline_path, expert_path, subject=None):
    if subject is None:
        base, specialist = joblib.load(baseline_path), joblib.load(expert_path)
    else:
        split = ("shoaib", subject)
        base = train(data, DOMAINS[:-1], hierarchical=False, held_out=split)
        meta, x = data["shoaib"]
        wrist = meta.position.eq("wrist")
        wrist_data = dict(data, shoaib=(meta[wrist], x[wrist]))
        specialist = train(wrist_data, ("shoaib", "hhar"), hierarchical=False, held_out=split)
    return {
        BASE: base, SPECIALIST: specialist,
        "balanced_universal": fit_weighted_booster(data, DOMAINS, subject),
        "automatic_shoaib_gate": AutomaticWristBlend(
            base, specialist, fit_placement_gate(data, ("shoaib",), subject)),
        "automatic_multi_gate": AutomaticWristBlend(
            base, specialist, fit_placement_gate(data, DOMAINS, subject)),
    }


def score_models(rows, cms, gates, dataset, meta, x, models):
    feats = split_features(x, "gait")
    for name, model in models.items():
        subset = meta.position.eq("wrist") if name == SPECIALIST else np.ones(len(meta), bool)
        add_scores(rows, cms, model, name, dataset, meta[subset], x[subset],
                   four_class=dataset == "uniud")
        if isinstance(model, AutomaticWristBlend):
            frame = meta.assign(wrist_weight=model.wrist_weight(feats))
            for (subject, pos), g in frame.groupby(["subject", "position"]):
                is_wrist = pos == "wrist"
                gates.append(dict(dataset=dataset, model=name, subject=subject, position=pos,
                                  windows=len(g), mean_wrist_weight=g.wrist_weight.mean(),
                                  gate_accuracy=((g.wrist_weight >= .5)==is_wrist).mean()))


def run(args):
    data = data_for(args)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    base = out / "boost_lowrate_multi.joblib"
    wrist = out / "wrist_expert.joblib"
    rows, cms, gates = [], [], []
    with threadpool_limits(limits=2):
        models = fit_models(data, base, wrist)
        for name in CANDIDATES:
            joblib.dump(models[name], out / f"{name}.joblib", compress=3)
        for test in ("uniud", "pamap"):
            score_models(rows, cms, gates, test, *data[test], models)
        meta, x = data["shoaib"]
        for subject in sorted(meta.subject.unique()):
            test = meta.subject.eq(subject)
            models = fit_models(data, base, wrist, subject)
            score_models(rows, cms, gates, "shoaib", meta[test], x[test], models)
            print(f"Evaluated {subject}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "universal_folds.csv", index=False)
    pd.concat(cms).to_csv(out / "universal_confusions.csv", index=False)
    summary = scores.groupby(["dataset", "position", "model"], as_index=False).mean(numeric_only=True)
    summary.to_csv(out / "universal_summary.csv", index=False)
    route = pd.DataFrame(gates)
    route.to_csv(out / "gate_folds.csv", index=False)
    route.groupby(["dataset", "position", "model"], as_index=False).mean(numeric_only=True).to_csv(
        out / "gate_summary.csv", index=False)
    protocol = dict(held_out_participant="Shoaib LOSO", external_datasets=["uniud","pamap"],
                    all_training_sources=DOMAINS, wrist_sources=["shoaib wrist","hhar"],
                    model_selection="Exploratory, reviewed benchmarks after training",
                    models=[BASE,SPECIALIST,*CANDIDATES], uses_placement_at_inference=False)
    (out / "universal_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(summary[["dataset","position","model","macro_f1","recall_walking"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for source in ("shoaib", "hapt", "motionsense", "uniud", "hhar", "pamap"):
        p.add_argument(f"--{source}", type=Path, required=True)
    p.add_argument("--base-cache", type=Path)
    p.add_argument("--wearable-cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    run(p.parse_args())
