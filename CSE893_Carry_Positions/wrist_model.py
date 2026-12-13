"""Hierarchical activity classifier and shared training functions."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from improve import SEED, split_features
from har import LABELS

GAIT = ("walking", "upstairs", "downstairs")
DOMAINS = ("shoaib", "hapt", "motionsense", "hhar")


def booster():
    return HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=31,
        learning_rate=.1, min_samples_leaf=24, l2_regularization=1,
        early_stopping=False, random_state=SEED)


class GaitHierarchy:
    """Route probability through a broad activity classifier and a gait specialist."""
    def __init__(self):
        self.route = booster()
        self.gait = booster()

    def fit(self, x, y, sample_weight):
        gait = np.isin(y, GAIT)
        self.route.fit(x, np.where(gait, "gait", y), sample_weight=sample_weight)
        self.gait.fit(x[gait], y[gait], sample_weight=sample_weight[gait])
        self.classes_ = np.sort(LABELS)
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, x):
        route = dict(zip(self.route.classes_, self.route.predict_proba(x).T))
        gait = dict(zip(self.gait.classes_, self.gait.predict_proba(x).T))
        return np.column_stack([route["gait"] * gait[c] if c in GAIT else route[c]
                                for c in self.classes_])

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


class ProbabilityBlend:
    """Average two models with the same class order."""
    def __init__(self, left, right):
        if not np.array_equal(left.classes_, right.classes_):
            raise ValueError("Both models must predict the same classes in the same order.")
        self.left, self.right = left, right
        self.classes_ = left.classes_
        self.n_features_in_ = left.n_features_in_

    def predict_proba(self, x):
        return (self.left.predict_proba(x) + self.right.predict_proba(x)) / 2

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


def train(datasets, sources, hierarchical, held_out=None):
    rows, features = [], []
    for name in sources:
        meta, x = datasets[name]
        mask = np.ones(len(meta), dtype=bool)
        if held_out is not None and held_out[0] == name:
            mask = meta.subject.to_numpy() != held_out[1]
        rows.append(meta.loc[mask].assign(domain=name))
        features.append(x[mask])
    table = pd.concat(rows, ignore_index=True)
    x = np.vstack(features)
    group = table.groupby(["label", "domain"]).label.transform("size")
    domains = table.groupby("label").domain.transform("nunique")
    weights = 1 / (group.to_numpy() * domains.to_numpy())
    weights /= weights.mean()
    gait = split_features(x, "lowrate")
    augmented = x[:, -gait.shape[1]:]
    model = GaitHierarchy() if hierarchical else booster()
    return model.fit(np.vstack([gait, augmented]), np.tile(table.label, 2),
                     sample_weight=np.tile(weights, 2))
