"""Unified five-class activity prediction without placement input."""
import numpy as np
import pandas as pd

from improve import split_features
from wrist_model import booster

POSITION = {"front_pocket": "right_pocket", "waist": "belt",
            "right_pocket": "right_pocket", "belt": "belt", "wrist": "wrist"}


def fit_arrays(datasets, sources, held_out=None):
    """Keep participant exclusions local to their source corpus."""
    meta, feat = [], []
    for source in sources:
        m, x = datasets[source]
        keep = np.ones(len(m), dtype=bool)
        if source == "shoaib" and held_out is not None:
            keep = m.subject.to_numpy() != held_out
        meta.append(m.loc[keep].assign(domain=source))
        feat.append(x[keep])
    rows = pd.concat(meta, ignore_index=True)
    rows["placement"] = rows.position.map(POSITION)
    x = np.vstack(feat)
    gait = split_features(x, "gait")
    return rows, np.vstack([gait, x[:, -gait.shape[1]:]])


def fit_weighted_booster(datasets, sources, held_out=None):
    """Assign half the weight per class to wrist and half to torso placements."""
    rows, data = fit_arrays(datasets, sources, held_out)
    rows["wear"] = np.where(rows.placement == "wrist", "wrist", "other")
    size = rows.groupby(["label", "placement", "domain"]).subject.transform("size")
    sources = rows.groupby(["label", "placement"]).domain.transform("nunique")
    positions = rows.groupby(["label", "wear"]).placement.transform("nunique")
    weights = (1 / (size * sources * positions)).to_numpy()
    weights /= weights.mean()
    return booster().fit(data, np.tile(rows.label, 2), sample_weight=np.tile(weights, 2))


def fit_placement_gate(datasets, sources, held_out=None):
    """Learn wrist versus other from the same acceleration features."""
    rows, data = fit_arrays(datasets, sources, held_out)
    wrist = rows.placement.eq("wrist")
    rows["wrist"] = wrist
    size = rows.groupby(["label", "wrist", "domain"]).subject.transform("size")
    sources = rows.groupby(["label", "wrist"]).domain.transform("nunique")
    weights = (1 / (size * sources)).to_numpy()
    weights /= weights.mean()
    return booster().fit(data, np.tile(wrist.to_numpy(), 2), sample_weight=np.tile(weights, 2))


class AutomaticWristBlend:
    """Blend general and wrist activity probabilities using an inferred placement."""
    def __init__(self, general, wrist, gate):
        if not np.array_equal(general.classes_, wrist.classes_):
            raise ValueError("Activity class order must match.")
        self.general, self.wrist, self.gate = general, wrist, gate
        self.classes_ = general.classes_
        self.n_features_in_ = general.n_features_in_

    def wrist_weight(self, x):
        return self.gate.predict_proba(x)[:, 1]

    def predict_proba(self, x):
        w = self.wrist_weight(x)[:, None]
        return (1 - w) * self.general.predict_proba(x) + w * self.wrist.predict_proba(x)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


class ConservativeWristBlend(AutomaticWristBlend):
    """Use wrist probabilities only when the placement estimator is confident."""
    def wrist_weight(self, x):
        probability = super().wrist_weight(x)
        # The wrist specialist gains weight gradually between 0.85 and 1.0.
        return np.clip((probability - 0.85) / 0.15, 0, 1)
