import numpy as np

results = np.array([
    [0.5122, 0.5444, 0.4515], # Cross-entropy
    [85.91, 86.66, 86.40], # Train accuracy
    [81.06, 79.84, 83.09], # Test accuracy
    [81.00, 79.98, 83.21], # F1-Score
    [100, 100, 100], # Epochs
])

names = ["Cross-entropy", "Train accuracy", "Test accuracy", "F1-score", "Epochs"]

for name, row in zip(names, results):
    print(name)
    print(f"Mean = {row.mean():.4f} | Sample std = {row.std(ddof=1):.4f}\n")
