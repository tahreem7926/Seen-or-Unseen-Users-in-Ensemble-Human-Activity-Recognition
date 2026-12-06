# Seen or Unseen Users? Evaluation Leakage, Error Overlap and Label-Free Adaptation in Ensemble Human Activity Recognition

**Tahreem Fatima** and **Malaika**
Department of Artificial Intelligence and Data Science, FAST-NUCES, Islamabad, Pakistan

i240025@isb.nu.edu.pk · i242025@isb.nu.edu.pk

This repository contains the code that reproduces every number, table and figure in the paper. It re-evaluates **MotionFusion** (Almulla *et al.*, 2025), a stacking ensemble for sensor-based human activity recognition that reports 99.56 % accuracy on UCI-HAR without stating its data split.

---

## Overview

MotionFusion stacks histogram gradient boosting (HGB), random forest (RF) and extra trees (ET) under a One-vs-Rest linear SVM meta-learner. In our re-implementation it reaches **99.39 %** accuracy on a random window split but only **94.88 %** on the official subject-independent split. On that split a single linear SVC reaches **96.74 %**.

This work examines three questions:

| | Research question |
|---|---|
| **RQ1** | How much of the random-split accuracy comes from overlapping neighboring windows, and how much from the same person appearing in both training and test data? |
| **RQ2** | Why does the ensemble lose more accuracy than a linear SVC on unseen users? |
| **RQ3** | Which label-free changes reduce this loss, and how much do a few labeled windows from the new user add? |

## Main findings

- **The reported accuracy depends on the evaluation protocol.** Accuracy falls once windows that overlap their neighbors are kept out of training, and falls again for unseen people. The overlap leakage helps the tree models far more than the linear SVC, so a random split reverses the ranking of the models.
- **The tree base learners make the same mistakes on new people.** Each tree repeats most of another tree's errors, while the linear SVC classifies many of the windows that all three trees miss. This leaves the stacking little to combine.
- **Per-user normalization is the most useful label-free change.** Self-training and selecting hyper-parameters on held-out subjects give smaller gains. Temporal smoothing, feature selection and few-label personalization do not help.
- **No variant significantly outperforms the plain linear SVC on unseen users** after correction for multiple comparisons.

## Evaluation protocol

| Stage | Data | Purpose |
|---|---|---|
| Development | Subject-grouped 5-fold cross-validation on the 21 official training subjects | All design choices |
| Final test | Train on the 21 training subjects, test once on the 9 official test subjects | Unbiased estimate |
| Statistics | Paired Wilcoxon signed-rank tests on per-subject accuracy (Holm-corrected); subject-level bootstrap 95 % confidence intervals | Significance and uncertainty |

Three protocols are used to measure the evaluation leakage:

1. **Random windows:** a shuffled 70/30 split.
2. **Blocked within runs:** the same people appear in training and test, but no training window overlaps a test window.
3. **Unseen subjects:** the official split.

The comparison is repeated over five random seeds.

## Repository structure

```
├── motionfusion.ipynb   # complete experiment pipeline (all results, tables and figures)
├── requirements.txt     # Python dependencies
└── README.md
```

## Notebook contents

| Section | Content |
|---|---|
| 1 | Setup, settings and software versions |
| 2 | Data set summary and recording-order check |
| 3 | Methods: stacking, per-user and selective normalization, feature selection, self-training, temporal smoothing |
| 4 | MotionFusion and its variants (A–H): development and final-test accuracy |
| 5, 5.1 | Wilcoxon tests and bootstrap confidence intervals |
| 6 | Meta-feature optimism, error overlap, per-subject accuracy, recall per activity, confusion matrices |
| 7 | Label-free adaptation by self-training |
| 8 | Causal temporal smoothing |
| 9, 9.1 | Accuracy under three evaluation protocols, and repetition over five seeds |
| 10 | Subject-aware hyper-parameter selection |
| 11 | Personalization with a few labeled windows |
| 12–13 | Overall summary, conclusions and limitations |

## Data set

The experiments use the [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) data set (Anguita *et al.*, 2013):

- 30 subjects, 6 activities and 10,299 windows.
- 561 pre-computed features.
- The official split has 21 training subjects and 9 test subjects.

The data set is not redistributed here. Download it from the UCI repository; the raw `Inertial Signals` folder is needed for the recording-order check.

## How to run

### On Kaggle (recommended)
1. Create a new notebook and import `motionfusion.ipynb`.
2. Add the UCI-HAR data set as an input.
3. In the first code cell, set `DATA_DIR` to the folder that contains `train/`, `test/`, `features.txt` and `activity_labels.txt`.
4. Run all cells.

A full run takes roughly 5–6 hours on a 4-core CPU session; no GPU is needed.

### Locally
```bash
git clone https://github.com/tahreem7926/Seen-or-Unseen-Users-in-Ensemble-Human-Activity-Recognition.git
cd Seen-or-Unseen-Users-in-Ensemble-Human-Activity-Recognition
pip install -r requirements.txt
jupyter notebook motionfusion.ipynb
```
Before running, set `DATA_DIR` and `CACHE` in the first code cell to local paths.

### Caching and reproducibility
- Every trained model's output is saved as a `.npy` file in `CACHE`. Later sections reuse the models of Section 4, and a restarted kernel resumes where it stopped.
- Nothing else is written to disk; all tables and figures are displayed inline.
- All settings are fixed in the first code cell: seed 50 as in the base paper, the grids, and the bootstrap and seed counts. Results are deterministic for a given data set, seed and library version. The software versions used are printed at the start of the run.

## Requirements

Python 3.10 or later with NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn and Jupyter (see `requirements.txt`).

## Citation

If you use this code, please cite the paper (citation details will be added after publication) and the base paper:

# Seen or Unseen Users? Evaluation Leakage, Error Overlap and Label-Free Adaptation in Ensemble Human Activity Recognition

**Tahreem Fatima** and **Malaika**
Department of Artificial Intelligence and Data Science, FAST-NUCES, Islamabad, Pakistan
i240025@isb.nu.edu.pk · i242025@isb.nu.edu.pk

This repository contains the code that reproduces every number, table and figure in the paper. It re-evaluates **MotionFusion** (Almulla *et al.*, 2025), a stacking ensemble for sensor-based human activity recognition that reports 99.56 % accuracy on UCI-HAR without stating its data split.

---

## Overview

MotionFusion stacks histogram gradient boosting (HGB), random forest (RF) and extra trees (ET) under a One-vs-Rest linear SVM meta-learner. In our re-implementation it reaches **99.39 %** accuracy on a random window split but only **94.88 %** on the official subject-independent split. On that split a single linear SVC reaches **96.74 %**.

This work examines three questions:

| | Research question |
|---|---|
| **RQ1** | How much of the random-split accuracy comes from overlapping neighboring windows, and how much from the same person appearing in both training and test data? |
| **RQ2** | Why does the ensemble lose more accuracy than a linear SVC on unseen users? |
| **RQ3** | Which label-free changes reduce this loss, and how much do a few labeled windows from the new user add? |

## Main findings

- **The reported accuracy depends on the evaluation protocol.** Accuracy falls once windows that overlap their neighbors are kept out of training, and falls again for unseen people. The overlap leakage helps the tree models far more than the linear SVC, so a random split reverses the ranking of the models.
- **The tree base learners make the same mistakes on new people.** Each tree repeats most of another tree's errors, while the linear SVC classifies many of the windows that all three trees miss. This leaves the stacking little to combine.
- **Per-user normalization is the most useful label-free change.** Self-training and selecting hyper-parameters on held-out subjects give smaller gains. Temporal smoothing, feature selection and few-label personalization do not help.
- **No variant significantly outperforms the plain linear SVC on unseen users** after correction for multiple comparisons.

## Evaluation protocol

| Stage | Data | Purpose |
|---|---|---|
| Development | Subject-grouped 5-fold cross-validation on the 21 official training subjects | All design choices |
| Final test | Train on the 21 training subjects, test once on the 9 official test subjects | Unbiased estimate |
| Statistics | Paired Wilcoxon signed-rank tests on per-subject accuracy (Holm-corrected); subject-level bootstrap 95 % confidence intervals | Significance and uncertainty |

Three protocols are used to measure the evaluation leakage:

1. **Random windows:** a shuffled 70/30 split.
2. **Blocked within runs:** the same people appear in training and test, but no training window overlaps a test window.
3. **Unseen subjects:** the official split.

The comparison is repeated over five random seeds.

## Repository structure

```
├── motionfusion.ipynb   # complete experiment pipeline (all results, tables and figures)
├── requirements.txt     # Python dependencies
├── LICENSE              # MIT License
└── README.md
```

## Notebook contents

| Section | Content |
|---|---|
| 1 | Setup, settings and software versions |
| 2 | Data set summary and recording-order check |
| 3 | Methods: stacking, per-user and selective normalization, feature selection, self-training, temporal smoothing |
| 4 | MotionFusion and its variants (A–H): development and final-test accuracy |
| 5, 5.1 | Wilcoxon tests and bootstrap confidence intervals |
| 6 | Meta-feature optimism, error overlap, per-subject accuracy, recall per activity, confusion matrices |
| 7 | Label-free adaptation by self-training |
| 8 | Causal temporal smoothing |
| 9, 9.1 | Accuracy under three evaluation protocols, and repetition over five seeds |
| 10 | Subject-aware hyper-parameter selection |
| 11 | Personalization with a few labeled windows |
| 12–13 | Overall summary, conclusions and limitations |

## Data set

The experiments use the [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) data set (Anguita *et al.*, 2013):

- 30 subjects, 6 activities and 10,299 windows.
- 561 pre-computed features.
- The official split has 21 training subjects and 9 test subjects.

The data set is not redistributed here. Download it from the UCI repository; the raw `Inertial Signals` folder is needed for the recording-order check.

## How to run

### On Kaggle (recommended)
1. Create a new notebook and import `motionfusion.ipynb`.
2. Add the UCI-HAR data set as an input.
3. In the first code cell, set `DATA_DIR` to the folder that contains `train/`, `test/`, `features.txt` and `activity_labels.txt`.
4. Run all cells.

A full run takes roughly 5–6 hours on a 4-core CPU session; no GPU is needed.

### Locally
```bash
git clone https://github.com/tahreem7926/Seen-or-Unseen-Users-in-Ensemble-Human-Activity-Recognition.git
cd Seen-or-Unseen-Users-in-Ensemble-Human-Activity-Recognition
pip install -r requirements.txt
jupyter notebook motionfusion.ipynb
```
Before running, set `DATA_DIR` and `CACHE` in the first code cell to local paths.

### Caching and reproducibility
- Every trained model's output is saved as a `.npy` file in `CACHE`. Later sections reuse the models of Section 4, and a restarted kernel resumes where it stopped.
- Nothing else is written to disk; all tables and figures are displayed inline.
- All settings are fixed in the first code cell: seed 50 as in the base paper, the grids, and the bootstrap and seed counts. Results are deterministic for a given data set, seed and library version. The software versions used are printed at the start of the run.

## Requirements

Python 3.10 or later with NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn and Jupyter (see `requirements.txt`).

## Citation

If you use this code, please cite the paper (citation details will be added after publication) and the base paper:

```bibtex
@article{almulla2025motionfusion,
  author  = {Almulla, H. K. and others},
  title   = {MotionFusion: A Robust Ensemble Learning Framework for Accurate Sensor-Based Human Activity Recognition},
  journal = {Iraqi Journal for Computer Science and Mathematics},
  volume  = {6},
  number  = {3},
  pages   = {211--225},
  year    = {2025},
  doi     = {10.52866/2788-7421.1289}
}
```

## License

This project is released under the [MIT License](LICENSE).

## License

This project is released under the [MIT License](LICENSE).
