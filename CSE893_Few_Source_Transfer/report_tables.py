"""Summarize the three external multi-activity evaluations."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MULTI_ACTIVITY_EXTERNAL = ["uniud", "pamap", "shl_preview"]


def main():
    position = pd.read_csv(HERE / "summary.csv")
    dataset = position.groupby(["source_count", "model", "dataset"], as_index=False).agg(
        positions=("position", "size"), accuracy=("accuracy", "mean"),
        macro_f1=("macro_f1", "mean"), walking_recall=("recall_walking", "mean"),
    )
    dataset.to_csv(HERE / "dataset_summary.csv", index=False)

    assert set(dataset.dataset) == set(MULTI_ACTIVITY_EXTERNAL)
    assert dataset.groupby("model").dataset.nunique().eq(len(MULTI_ACTIVITY_EXTERNAL)).all()
    external = dataset.groupby(["source_count", "model"], as_index=False).agg(
        mean_external_accuracy=("accuracy", "mean"),
        mean_external_macro_f1=("macro_f1", "mean"),
    )
    external.sort_values(
        ["source_count", "mean_external_macro_f1"], ascending=[True, False]
    ).to_csv(HERE / "shared_external_comparison.csv", index=False)


if __name__ == "__main__":
    main()
