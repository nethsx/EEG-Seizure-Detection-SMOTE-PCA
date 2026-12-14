"""Reduce the EEG features with PCA, then balance the training data with SMOTE."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Use the same standardized split for every experiment.
X_train = np.load('X_train.npy')
X_test = np.load('X_test.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

print("Data loaded successfully")
print(f"X_train shape: {X_train.shape}")
print(f"Class distribution before PCA: {dict(zip(*np.unique(y_train, return_counts=True)))}")

# Learn the PCA directions from the original training set.
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train)
# Project the test set using those same directions.
X_test_pca = pca.transform(X_test)

print(f"\nPCA components selected: {pca.n_components_}")
print(f"Training shape after PCA: {X_train_pca.shape}")

# Generate synthetic seizure samples in the reduced training space.
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_pca, y_train)

print("\nAfter SMOTE:")
print(f"Training size: {X_train_balanced.shape}")
print(f"Class distribution: {dict(zip(*np.unique(y_train_balanced, return_counts=True)))}")

# Use the same classifier settings for both pipeline orders and the baseline.
classifiers = {
    'SVM': SVC(kernel='rbf', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
}

results = {}

for name, classifier in classifiers.items():
    print(f"\nTraining {name}...")
    classifier.fit(X_train_balanced, y_train_balanced)
    predictions = classifier.predict(X_test_pca)

    metrics = {
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions),
        'Recall': recall_score(y_test, predictions),
        'F1': f1_score(y_test, predictions),
    }
    results[name] = metrics

    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall:    {metrics['Recall']:.4f}")
    print(f"F1 Score:  {metrics['F1']:.4f}")

    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5, 4))
    class_names = ['Non-Seizure', 'Seizure']
    sns.heatmap(
        matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f'{name} -- Pipeline B (PCA -> SMOTE)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'pipeline_b_{name.lower().replace(" ", "_")}_cm.png')
    plt.close()
    print("Confusion matrix saved.")

print("\n--- Pipeline B Results Summary (PCA -> SMOTE) ---")
print(f"{'Classifier':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
for name, metrics in results.items():
    print(
        f"{name:<15} {metrics['Accuracy']:>10.4f} {metrics['Precision']:>10.4f}"
        f" {metrics['Recall']:>10.4f} {metrics['F1']:>10.4f}"
    )

np.save('results_pipeline_b.npy', results)
print("\nPipeline B complete. Results saved.")