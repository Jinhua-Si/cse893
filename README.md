# Activity Recognition Across Phone Carrying Positions

CSE 893 final project by Jinhua Si. The system predicts stationary, level walking, upstairs, downstairs, or cycling from three-axis acceleration. It uses gravity-aligned features, simulated low-rate training examples, and weighted gradient boosting. The wrist-aware model blends general and wrist-specific predictions using an estimated wrist score.

| Directory | Contents |
| --- | --- |
| [CSE893_Carry_Positions](CSE893_Carry_Positions) | Feature extraction, training, wrist modeling, participant-disjoint evaluation, and aggregate results |
| [CSE893_Baselines](CSE893_Baselines) | Majority-class, random-forest, and logistic-regression comparisons |
| [CSE893_Few_Source_Transfer](CSE893_Few_Source_Transfer) | Two- and three-source training experiments on held-out UNIUD, PAMAP2, and SHL Preview Bag |
| [CSE893_Motion_Demo](CSE893_Motion_Demo) | Motion Lab browser interface, offline replay, and local inference server |

## Run Motion Lab

Open [CSE893_Motion_Demo/index.html](CSE893_Motion_Demo/index.html) in a browser after downloading the repository. The bundled pocket, wrist, and arm examples use selected excerpts from UNIUD participant 1, resampled onto the display grid and separated by gaps. Replay and result export work offline. Dataset attribution appears in [UNIUD-LICENSE.md](CSE893_Motion_Demo/UNIUD-LICENSE.md).

After training the models, run `python CSE893_Motion_Demo/server.py` and open `http://127.0.0.1:8766/`. To classify a recording, export **Acceleration with g** from phyphox as CSV or ZIP. The first columns must be time in seconds and x, y, z acceleration in m/s². The original and expanded models are written by the commands below. Use Python 3.9-3.12 and install the pinned dependencies with `python -m pip install -r requirements.txt`.

## Data sources

Download the original corpora from their publishers. The repository includes evaluation tables and short attributed UNIUD replay excerpts.

| Dataset | Location expected by the scripts |
| --- | --- |
| [Shoaib](https://www.utwente.nl/en/eemcs/ps/research/dataset/) | Directory with `Participant_*.csv` |
| [HAPT](https://doi.org/10.24432/C54G7M) | Directory containing `RawData/` |
| [MotionSense](https://github.com/mmalekzadeh/motion-sense) | `A_DeviceMotion_data/` with activity subdirectories and `sub_*.csv` |
| [HHAR](https://doi.org/10.24432/C5689X) | `Watch_accelerometer.csv` |
| [Self Phone](https://github.com/AZI350/Smartphone-IMU-Three-Positions-Dataset/tree/348768b8034ccd7d01d696cd62cc1d673a34a186) | Directory with `participant_*` subdirectories |
| [UNIUD](https://github.com/MITEL-UNIUD/UNIUD-DA-AD) | Directory with `pocket.csv`, `wrist.csv`, and `arm.csv` |
| [PAMAP2](https://doi.org/10.24432/C5NW2H) | Directory containing `Protocol/` |
| [SHL Preview](https://www.sussex.ac.uk/strc/research/wearable/locomotion-transportation) | Preview root with `User1/220617`, `User2/140617`, and `User3/030717`, each containing `Bag_Motion.txt` and `Label.txt` |

## Reproduce the reported experiments

Run from the repository root. Replace the example paths with your dataset locations.

```sh
mkdir -p cache
for study in wrist_study wrist_expert universal_study guarded_study; do
  python "CSE893_Carry_Positions/$study.py" \
    --shoaib /path/to/Shoaib --hapt /path/to/HAPT \
    --motionsense /path/to/A_DeviceMotion_data --uniud /path/to/UNIUD-DA-AD \
    --hhar /path/to/Watch_accelerometer.csv --pamap /path/to/PAMAP2_Dataset \
    --base-cache cache/base.joblib --wearable-cache cache/wearables \
    --out CSE893_Carry_Positions/results
done

python CSE893_Carry_Positions/carry_study.py \
  --base-cache cache/base.joblib --hhar-cache cache/wearables/hhar.joblib \
  --pamap-cache cache/wearables/pamap.joblib --self-phone /path/to/Self-Phone \
  --uniud /path/to/UNIUD-DA-AD
python CSE893_Carry_Positions/shl_bag_eval.py --shl /path/to/SHLDataset_preview_v1

python CSE893_Few_Source_Transfer/evaluate.py \
  --base-cache cache/base.joblib --wearable-cache cache/wearables \
  --self-phone /path/to/Self-Phone --uniud /path/to/UNIUD-DA-AD \
  --shl /path/to/SHLDataset_preview_v1
python CSE893_Few_Source_Transfer/report_tables.py
```

See the [baseline README](CSE893_Baselines/README.md) for its evaluation command. The [placement results](CSE893_Carry_Positions/results/carry_summary.csv) and [cross-dataset comparison](CSE893_Few_Source_Transfer/shared_external_comparison.csv) can be read without running training. In the source-subset experiment, Shoaib + HAPT + HHAR achieved 73.59% mean accuracy and 0.721 Macro-F1 on UNIUD, PAMAP2, and SHL Preview Bag, versus 74.74% and 0.727 for the five-source reference.
