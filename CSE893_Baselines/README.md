# CSE 893 classical activity-recognition baselines

`baseline_summary.csv` reports participant-mean accuracy, macro-F1 and activity recall by test dataset and carrying position. A rerun writes participant-level scores to `baseline_folds.csv`. The expanded booster row comes from the original Carry Positions runs. The evaluation checks that every method uses the same number of windows per participant and position as that run.

| Method | Features | Training |
| --- | --- | --- |
| Majority class | None | Most frequent class among the original training windows |
| Basic random forest | 45 axis and gravity-aligned time and frequency statistics | 80 trees, maximum depth 16, minimum leaf size 2, original-rate training windows |
| Gait logistic regression | 93 gravity-aligned gait features | L2-regularized multinomial logistic regression with training-only standardization, C = 1 |
| Gait random forest | 93 gravity-aligned gait features | Same forest settings as the basic forest |
| Expanded gradient booster | 93 gravity-aligned gait features | Original Carry Positions configuration |

The trainable baselines use the same five source corpora as the expanded model. They also reuse its per-class and per-corpus sample weights. The gait-feature baselines use both the original and the synthetic low-rate feature views, as the booster does. The basic random forest tests a simpler end-to-end recipe. The gait random forest and logistic regression isolate classifier choice under the shared representation and training views. The baseline settings are fixed.

Self Phone uses the original three participant-disjoint folds. For UNIUD, PAMAP2 and SHL Preview, all five training corpora are available and the evaluated dataset is excluded from fitting. The SHL data and sample selection are the same as the Carry Positions experiment. One participant provides the 300 SHL cycling windows. Models predict five activities. Macro-F1 averages the classes present for the participant, and predictions of other classes still count as errors. The backpack and handbag results each come from three people.

## Reproduce

With the Carry Positions dependencies installed, place this folder beside `CSE893_Carry_Positions`. Recreate or reuse that study's feature caches and run:

```sh
python evaluate.py --base-cache /path/to/improvement_cache.joblib \
  --hhar-cache /path/to/hhar.joblib --pamap-cache /path/to/pamap.joblib \
  --self-phone /path/to/Self-Phone --uniud /path/to/UNIUD-DA-AD \
  --shl /path/to/SHLDataset_preview_v1
```

The SHL root must contain one recording day per user: User1/220617, User2/140617 and User3/030717, with `Bag_Motion.txt` and `Label.txt` in each day.

The classifier choices are established baselines in [Shoaib et al., Sensors 2014, Table 3](https://doi.org/10.3390/s140610146). These runs use this project's accelerometer-only features, activity definitions and participant splits. They do not use the published scores as comparison values.

## Main results

| Method | Backpack | Handbag | SHL Bag | UNIUD wrist |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 0.158 | 0.158 | 0.278 | 0.101 |
| Basic random forest | 0.674 | 0.661 | 0.756 | 0.423 |
| Gait logistic regression | 0.655 | 0.523 | 0.795 | 0.605 |
| Gait random forest | 0.734 | 0.629 | 0.805 | 0.606 |
| Expanded gradient booster | 0.727 | 0.589 | 0.813 | 0.613 |

Values are mean macro-F1 across test participants. The basic random forest reaches 75.6% accuracy on both backpack and handbag. The gait forest is the strongest backpack method by macro-F1. The gradient booster scores highest on the independent SHL Bag and UNIUD wrist tests among these rows. The bag samples support descriptive comparisons.
