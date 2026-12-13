# Cross-dataset activity recognition with two or three training sources

The candidate training pool is Shoaib, HAPT, MotionSense, HHAR, and Self Phone. Each reduced model uses two or three of those datasets. All models are evaluated on the same three unseen datasets: UNIUD, PAMAP2, and SHL Preview Bag. The five-source model from checkpoint1 is the reference.

The study covers seven two-source and nine three-source combinations that retain all five output labels. Four combinations without a cycling source are recorded in the configuration table.

## Training and scoring

All models share the checkpoint's 93 gravity-aligned gait features, simulated low-rate views, class/source weighting rule, and fixed gradient-boosting settings. Training subsets vary in both window count and source composition. The three test datasets were held out from training and calibration. The leading combinations were identified after scoring the sweep, so these comparisons are exploratory.

Accuracy and Macro-F1 are averaged over participants for each position, then over positions within each dataset, then equally across the three test datasets. UNIUD covers four activities across pocket, wrist, and arm. PAMAP2 evaluates wrist recordings, with label coverage varying by participant. SHL Preview evaluates stationary, walking, and cycling in the Bag position. Each target is scored on the activities present for each participant.

## Results

| Training sources | Original training windows | Mean external accuracy | Mean external Macro-F1 |
|---|---:|---:|---:|
| Shoaib + HAPT | 28,477 | 72.64% | 0.705 |
| Shoaib + HAPT + HHAR | 33,274 | 73.59% | 0.721 |
| All five sources | 53,880 | 74.74% | 0.727 |

Shoaib + HAPT + HHAR achieved the highest mean Macro-F1 among the reduced-source combinations. It used 38.2% fewer original training windows than the reference, with a 1.15-percentage-point difference in mean accuracy.

| External test dataset | Three-source accuracy | Five-source accuracy | Three-source Macro-F1 | Five-source Macro-F1 |
|---|---:|---:|---:|---:|
| UNIUD | 70.01% | 71.54% | 0.697 | 0.708 |
| PAMAP2 | 77.93% | 77.42% | 0.677 | 0.662 |
| SHL Preview Bag | 72.83% | 75.26% | 0.789 | 0.813 |

## Files and reproduction

- `shared_external_comparison.csv` reports the three-dataset averages for every configuration.
- `summary.csv` and `dataset_summary.csv` give the scores by position and dataset.
- `training_configurations.csv` lists the source subsets and original training-window counts.

See the [repository README](../README.md#reproduce-the-reported-experiments) for the training and evaluation commands. The evaluation writes participant scores and saves selected trained boosters locally.
