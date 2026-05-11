"""Bagging ensemble of decision trees."""
import numpy as np
from .decision_tree import DecisionTree

class BaggingClassifier:
    """Bagging (Bootstrap Aggregating) classifier."""
    def __init__(self, n_estimators=50, max_depth=None, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        self.trees = []
        for _ in range(self.n_estimators):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[idx], y[idx]

            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        majority = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=preds)
        return majority