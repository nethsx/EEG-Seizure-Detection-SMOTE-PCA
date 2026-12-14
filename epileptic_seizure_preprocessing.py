"""Prepare the shared train and test data for the EEG experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('epileptic_seizure_recognition.csv', header=0)

# Preview the data and column types before preparing the inputs.
print(df.head())
print(df.dtypes)

# The CSV row identifier is excluded from the model features.
df = df.drop(columns=['Unnamed'], errors='ignore')
# Class 1 means seizure. All other classes become non-seizure (0).
df['y'] = df['y'].eq(1).astype(int)

X = df.drop(columns=['y'])
y = df['y']

print("Class distribution:")
print(y.value_counts())

sns.countplot(x=y)
plt.title('Class Distribution (1=Seizure, 0=Non-Seizure)')
plt.xlabel('Class')
plt.ylabel('Count')
plt.savefig('class_distribution.png')
plt.close()

# Keep the seizure proportion similar across the two sets.
# This split is by EEG window, so recordings can appear in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Use the training mean and scale for both sets.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train.to_numpy())
np.save('y_test.npy', y_test.to_numpy())

print("Data saved successfully")