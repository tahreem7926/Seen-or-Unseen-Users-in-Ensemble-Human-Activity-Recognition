<p align="center">
  <img src="assets/banner.svg" width="100%" alt="Seen or Unseen Users?: Evaluation leakage, error overlap and label-free adaptation in ensemble Human Activity Recognition.">
</p>

# Seen or Unseen Users? Evaluation Leakage, Error Overlap and Label-Free Adaptation in Ensemble Human Activity Recognition

**Tahreem Fatima** and **Malaika**
Department of Artificial Intelligence and Data Science, FAST-NUCES, Islamabad, Pakistan
i240025@isb.nu.edu.pk · i242025@isb.nu.edu.pk

This repository contains the code that reproduces every number, table and figure in the paper. The paper re-evaluates **MotionFusion** (Almulla *et al.*, 2025), a stacking ensemble for sensor-based human activity recognition (HAR) that reports 99.56 % accuracy on UCI-HAR without stating its data split.

---

<!-- Screenshot: save one as assets/screenshot.png (suggested: the accuracy-by-protocol chart from the notebook),
     then replace this comment with: <p align="center"><img src="assets/screenshot.png" width="85%" alt="Seen or Unseen Users? screenshot"></p> -->

## Overview

MotionFusion stacks histogram gradient boosting (HGB), random forest (RF) and extra trees (ET) under a One-vs-Rest linear SVM meta-learner. In our re-implementation it reaches **99.39 %** on a random window split but only **94.88 %** on the official subject-independent split. On that split a plain linear SVC reaches **96.74 %**.

The study addresses three research questions:

| | Research question |
|---|---|
| **RQ1** | How much of the random-split accuracy comes from overlapping neighboring windows, and how much from the same person appearing in both training and test data? |
| **RQ2** | Why does the ensemble lose more accuracy than a linear SVC on unseen users? |
| **RQ3** | Which label-free changes reduce this loss, and how much do a few labeled windows from the new user add? |

## Main findings

- **The reported accuracy depends on the evaluation protocol.**
  - About half of MotionFusion's drop comes from overlapping windows; the rest comes from meeting a new person.
  - Over five random seeds, window-overlap leakage adds 2.0–2.8 points to every tree model but only 0.4 points to the linear SVC.
  - As a result, the random split reverses the model ranking in every seed.
- **The tree base learners make the same mistakes on new people.**
  - Each tree repeats 64–84 % of another tree's errors, which leaves the stacking meta-learner little to combine.
  - The meta-features are not over-optimistic.
- **Per-user normalization is the most useful label-free change.**
  - It gives +2.1 to +2.5 points in subject-grouped cross-validation.
  - Self-training on unlabeled windows adds a small, consistent gain (+0.77 points, p = 0.006).
  - Selecting hyper-parameters on held-out subjects raises HGB by 1.5 points on unseen users.
- **No variant outperforms the plain linear SVC on the nine test users.** This holds for both Holm-corrected Wilcoxon tests and subject-level bootstrap 95 % confidence intervals.
- **Temporal smoothing, feature selection and few-label personalization do not help.**

### Accuracy (%) under three evaluation protocols (mean ± SD over seeds 50–54)

| Model | P1 random windows | P2 blocked within runs | P3 unseen subjects | Overlap effect (P1−P2) | New-person effect (P2−P3) |
|---|---|---|---|---|---|
| Linear SVC | 98.54 ± 0.25 | **98.18 ± 0.00** | **96.74 ± 0.00** | **0.36 ± 0.25** | **1.44 ± 0.00** |
| HGB | 99.17 ± 0.16 | 97.04 ± 0.00 | 93.62 ± 0.00 | 2.12 ± 0.16 | 3.42 ± 0.00 |
| Random Forest | 97.67 ± 0.44 | 95.66 ± 0.07 | 92.55 ± 0.22 | 2.01 ± 0.39 | 3.12 ± 0.23 |
| Extra Trees | 98.27 ± 0.35 | 95.52 ± 0.23 | 93.78 ± 0.25 | 2.76 ± 0.42 | 1.73 ± 0.45 |
| MotionFusion | **99.18 ± 0.17** | 96.93 ± 0.21 | 95.05 ± 0.10 | 2.26 ± 0.17 | 1.88 ± 0.29 |

### Selected models on unseen users (pooled accuracy, %, with subject-level bootstrap 95 % CI)

| Model | Development (21 subjects, grouped 5-fold CV) | Final test (9 unseen subjects) |
|---|---|---|
| Linear SVC | 94.15 [90.94, 96.71] | 96.74 [93.86, 98.91] |
| Linear SVC + per-user normalization | 96.23 [93.95, 97.88] | 96.64 [94.15, 98.61] |
| MotionFusion (baseline) | 93.42 [90.42, 96.12] | 94.88 [91.69, 97.55] |
| E: grouped stacking + SVC learner + per-user normalization | **96.63** [94.71, 98.10] | 96.17 [92.30, 98.92] |
| H: E with selective normalization* | 95.17 [93.01, 97.00] | **97.01** [95.15, 98.47] |

\*H was designed after inspecting E's final-test errors, so its test result is not an independent confirmation.

## Evaluation protocol

| Stage | Data | Purpose |
|---|---|---|
| Development | Subject-grouped 5-fold cross-validation on the 21 official training subjects | All design choices |
| Final test | Train on the 21 training subjects, test once on the 9 official test subjects | Unbiased estimate |
| Statistics | Paired Wilcoxon signed-rank tests on per-subject accuracy (Holm-corrected); subject-level bootstrap 95 % confidence intervals (10,000 resamples) | Significance and uncertainty |

Three protocols are used to measure the evaluation leakage, each repeated over five seeds:

1. **Random windows:** a shuffled 70/30 split.
2. **Blocked within runs:** the same people appear in training and test, but no training window overlaps a test window.
3. **Unseen subjects:** the official split.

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

A full run took 313 minutes (about 5 hours) on a 4-core CPU session; no GPU is needed.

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
- All settings are fixed in the first code cell: seed 50 as in the base paper, the grids, and the bootstrap and seed counts.
- Results are deterministic for a given data set, seed and library version.
- The published results were produced with Python 3.13, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 and SciPy 1.16.3.

## Citation

If you use this code, please cite the paper (citation details will be added after publication) and the base paper:

```bibtex
@article{almulla2025motionfusion,
  author  = {Almulla, H. K. and Mohammed, H. J. and Al-Waisy, A. S. and Al-Fahdawi, S. and Had, A. A. and AL-Attar, B.},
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

---

<p align="center"><sub>Part of the work at <a href="https://github.com/tahreem7926">github.com/tahreem7926</a></sub></p>
