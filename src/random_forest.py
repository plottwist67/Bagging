"""Random Forest: bagging + random feature selection."""
import numpy as np
from .decision_tree import DecisionTree

class RandomTree(DecisionTree):
    def __init__(self, max_depth=None, min_samples_split=2,
                 n_selected_features=None, random_state=None):
        super().__init__(max_depth, min_samples_split)
        self.n_selected_features = n_selected_features
        self.random_state = random_state
        np.random.seed(random_state)

    def _best_split(self, X, y, n_features):
        selected = np.random.choice(n_features, self.n_selected_features, replace=False)
        best_gain = -1
        best_feature, best_threshold = None, None
        parent_impurity = self._gini(y)

        for feature in selected:
            sorted_idx = np.argsort(X[:, feature])
            X_sorted = X[sorted_idx, feature]
            y_sorted = y[sorted_idx]

            for i in range(1, len(X_sorted)):
                if X_sorted[i] == X_sorted[i-1]:
                    continue
                threshold = (X_sorted[i] + X_sorted[i-1]) / 2.0

                left_mask = X[:, feature] <= threshold
                if np.sum(left_mask) == 0 or np.sum(left_mask) == len(y):
                    continue

                left_impurity = self._gini(y[left_mask])
                right_impurity = self._gini(y[~left_mask])
                w_avg = (np.sum(left_mask) * left_impurity +
                         np.sum(~left_mask) * right_impurity) / len(y)
                gain = parent_impurity - w_avg

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        if best_gain == -1:
            return None, None, 0
        return best_feature, best_threshold, best_gain


class RandomForest:
    def __init__(self, n_estimators=50, max_features='sqrt',
                 max_depth=None, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
        self.n_selected_features = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape

        if self.max_features == 'sqrt':
            self.n_selected_features = int(np.sqrt(n_features))
        else:
            self.n_selected_features = n_features

        self.trees = []
        for _ in range(self.n_estimators):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[idx], y[idx]

            tree = RandomTree(max_depth=self.max_depth,
                              min_samples_split=self.min_samples_split,
                              n_selected_features=self.n_selected_features,
                              random_state=np.random.randint(1e6))
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        majority = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=preds)
        return majority