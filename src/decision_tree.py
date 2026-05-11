"""Decision Tree (CART) for classification using Gini impurity."""
import numpy as np
from collections import Counter

class DecisionNode:
    """Node of a decision tree."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    """CART decision tree classifier."""
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Stopping conditions
        if (depth == self.max_depth) or (n_samples < self.min_samples_split) or (n_classes == 1):
            leaf_value = self._most_common_label(y)
            return DecisionNode(value=leaf_value)

        best_feat, best_thresh, best_gain = self._best_split(X, y, n_features)

        if best_gain <= 0:
            leaf_value = self._most_common_label(y)
            return DecisionNode(value=leaf_value)

        left_idx = X[:, best_feat] <= best_thresh
        right_idx = ~left_idx
        left = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return DecisionNode(best_feat, best_thresh, left, right)

    def _best_split(self, X, y, n_features):
        best_gain = -1
        best_feature, best_threshold = None, None
        parent_impurity = self._gini(y)

        for feature in range(n_features):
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

    @staticmethod
    def _gini(y):
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    @staticmethod
    def _most_common_label(y):
        return Counter(y).most_common(1)[0][0]

    def predict(self, X):
        return np.array([self._traverse(x, self.root) for x in X])

    def _traverse(self, x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)