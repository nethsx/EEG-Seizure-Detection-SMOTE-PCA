# EEG-Based Epileptic Seizure Detection

A comparative machine learning study investigating the impact of SMOTE and PCA preprocessing order on EEG-based epileptic seizure detection.

## About the Project

Does applying SMOTE before PCA improve seizure detection compared to applying PCA before SMOTE?

This project explores how the interaction between class balancing and dimensionality reduction affects classification performance on imbalanced EEG data.

Three preprocessing configurations are evaluated across three machine learning classifiers, resulting in nine experiments. The primary focus is seizure recall, alongside accuracy, precision and F1 score.

## Dataset

The project uses the [Epileptic Seizure Recognition dataset](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition), originally derived from EEG recordings collected by Andrzejak et al.

| Property | Value |
|---|---|
| Total samples | 11,500 |
| Features per sample | 178 |
| Original classes | 5 |
| Classification type | Binary |
| Seizure samples | 2,300 |
| Non-seizure samples | 9,200 |
| Class imbalance ratio | 4:1 |
| Train-test split | 80:20 |

The original five classes are converted into two categories.

- **1 — Seizure:** EEG windows containing seizure activity.
- **0 — Non-seizure:** EEG windows belonging to original classes 2–5.

![Class Distribution](results/class_distribution.png)

## Methodology

### Data Preprocessing

- Removal of the identifier column.
- Conversion of multiclass labels into binary labels.
- Stratified 80:20 train-test splitting.
- Feature standardization using StandardScaler.
- Consistent random state of 42 for reproducibility.
- Reuse of the same train-test split across all experiments.

### Preprocessing Pipelines

| Configuration | Processing Order | Training Samples | Features |
|---|---|---:|---:|
| Baseline | Standardization | 9,200 | 178 |
| Pipeline A | Standardization → SMOTE → PCA | 14,720 | 38 |
| Pipeline B | Standardization → PCA → SMOTE | 14,720 | 39 |

**Pipeline A — SMOTE → PCA**

Synthetic seizure samples are generated in the original 178-dimensional standardized feature space. PCA is subsequently applied to the balanced training dataset.

**Pipeline B — PCA → SMOTE**

PCA is applied to the original standardized training dataset. Synthetic seizure samples are then generated in the reduced feature space.

Both pipelines retain at least 95% of the explained variance through PCA. SMOTE is applied exclusively to the training data, and preprocessing transformations are fitted using training data only.

### Machine Learning Classifiers

- **Support Vector Machine (SVM)** — RBF kernel for nonlinear classification.
- **Random Forest (RF)** — Ensemble of 100 decision trees.
- **XGBoost** — Gradient-boosted decision trees with binary logistic loss.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified samples |
| Precision | Proportion of predicted seizure windows that are actual seizures |
| Recall | Proportion of actual seizure windows correctly detected |
| F1 Score | Harmonic mean of precision and recall |

Recall is prioritized because the study focuses on reducing missed seizure windows.

## Experimental Results

All nine classifier-pipeline combinations are evaluated on the same held-out test set containing 2,300 EEG windows, including 460 seizure windows and 1,840 non-seizure windows.

| Pipeline | Classifier | Accuracy | Precision | Recall | F1 Score |
|---|---|---:|---:|---:|---:|
| Baseline | SVM | 97.09% | 95.38% | 89.78% | 92.50% |
| Baseline | Random Forest | **97.57%** | 95.09% | 92.61% | 93.83% |
| Baseline | XGBoost | **97.57%** | **96.54%** | 91.09% | 93.74% |
| SMOTE → PCA | SVM | 97.43% | 90.51% | 97.39% | 93.82% |
| SMOTE → PCA | Random Forest | 96.48% | 85.69% | **98.91%** | 91.83% |
| SMOTE → PCA | XGBoost | 97.52% | 90.71% | 97.61% | **94.03%** |
| PCA → SMOTE | SVM | 97.43% | 90.67% | 97.17% | 93.81% |
| PCA → SMOTE | Random Forest | 96.52% | 85.98% | 98.70% | 91.90% |
| PCA → SMOTE | XGBoost | 97.48% | 91.02% | 96.96% | 93.89% |

## Cross-Pipeline Comparison

### Seizure Recall

![Seizure Recall Comparison](results/chart_recall.png)

### Accuracy and F1 Score

| Accuracy | F1 Score |
|:---:|:---:|
| ![Accuracy](results/chart_accuracy.png) | ![F1 Score](results/chart_f1.png) |

## Confusion Matrices

<details>
<summary><b>Baseline</b></summary>

| SVM | Random Forest | XGBoost |
|:---:|:---:|:---:|
| ![SVM](results/e1_svm_cm.png) | ![RF](results/e1_random_forest_cm.png) | ![XGBoost](results/e1_xgboost_cm.png) |

</details>

<details>
<summary><b>Pipeline A — SMOTE → PCA</b></summary>

| SVM | Random Forest | XGBoost |
|:---:|:---:|:---:|
| ![SVM](results/pipeline_a_svm_cm.png) | ![RF](results/pipeline_a_random_forest_cm.png) | ![XGBoost](results/pipeline_a_xgboost_cm.png) |

</details>

<details>
<summary><b>Pipeline B — PCA → SMOTE</b></summary>

| SVM | Random Forest | XGBoost |
|:---:|:---:|:---:|
| ![SVM](results/pipeline_b_svm_cm.png) | ![RF](results/pipeline_b_random_forest_cm.png) | ![XGBoost](results/pipeline_b_xgboost_cm.png) |

</details>

## Key Findings

- Both preprocessing pipelines improved seizure recall by **5.87–7.61 percentage points** relative to the baseline.
- SMOTE followed by PCA achieved slightly higher recall across all three classifiers.
- Random Forest with SMOTE → PCA achieved the highest recall of **98.91%**, detecting 455 out of 460 seizure windows.
- XGBoost with SMOTE → PCA achieved the highest F1 score of **94.03%**.
- Improved recall came with reduced precision across all three classifiers.
- The difference between the two preprocessing orders was relatively small, corresponding to one to three additional seizure windows detected.

Overall, combining SMOTE and PCA produced a larger improvement in seizure recall than reversing their order on the evaluated split.

## Project Structure

```text
EEG-Seizure-Detection-SMOTE-PCA/
│
├── results/                             # Confusion matrices and comparison graphs
├── epileptic_seizure_preprocessing.py   # Data preparation and standardization
├── e1_baseline.py                       # Baseline classification
├── pipeline_a.py                        # SMOTE followed by PCA
├── pipeline_b.py                        # PCA followed by SMOTE
├── charts.py                            # Automated performance comparisons
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Files excluded from version control
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.13.9 (tested version)
- pip

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) and place the CSV file in the project root directory with the following filename.

```text
epileptic_seizure_recognition.csv
```

### 3. Run the Project

Execute the scripts in the following order from the project root directory.

```bash
python epileptic_seizure_preprocessing.py
python e1_baseline.py
python pipeline_a.py
python pipeline_b.py
python charts.py
```

The preprocessing script generates the standardized training and testing arrays.

Each classification script trains the three classifiers, evaluates their performance and saves the corresponding metrics and confusion matrices.

The final script automatically loads the saved experimental results and generates comparative bar graphs.

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Matplotlib
- Seaborn

## Limitations

- The current implementation uses a row-level train-test split, allowing windows from the same EEG recording to appear in both training and testing subsets.
- The reported results describe performance on held-out EEG windows and may overestimate performance on unseen recordings.
- The individual effects of SMOTE and PCA were not evaluated independently.

## Future Improvements

- Implement recording-level train-test splitting.
- Evaluate performance using grouped cross-validation.
- Extend the comparison to additional EEG datasets.
- Investigate preprocessing order across deep learning architectures.

---

**Disclaimer:** This is an academic project intended for educational and research purposes only. It should not be used for clinical diagnosis, real-time seizure detection, or medical decision-making.
