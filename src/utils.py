"""Utility functions."""
import numpy as np

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs ** 2)