"""Unit tests for decision tree, bagging, random forest."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from src.decision_tree import DecisionTree
from src.bagging import BaggingClassifier
from src.random_forest import RandomForest
from src.utils import accuracy

def test_decision_tree_simple():
    X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTree(max_depth=2, min_samples_split=2)
    tree.fit(X, y)
    pred = tree.predict(X)
    assert accuracy(y, pred) == 1.0

def test_decision_tree_gini():
    y = np.array([0, 0, 1, 1, 1])
    gini = DecisionTree._gini(y)
    expected = 1 - (0.4**2 + 0.6**2)
    assert np.isclose(gini, expected)

def test_bagging():
    X = np.random.randn(100, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    bag = BaggingClassifier(n_estimators=5, max_depth=3, random_state=42)
    bag.fit(X, y)
    pred = bag.predict(X)
    # Should achieve high training accuracy
    assert accuracy(y, pred) > 0.8

def test_random_forest():
    X = np.random.randn(100, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rf = RandomForest(n_estimators=5, max_features='sqrt', max_depth=3, random_state=42)
    rf.fit(X, y)
    pred = rf.predict(X)
    assert accuracy(y, pred) > 0.8

def test_consistency():
    # Check that random forest with all features = bagging
    X = np.random.randn(50, 3)
    y = (X[:, 0] > 0).astype(int)
    bag = BaggingClassifier(n_estimators=10, max_depth=2, random_state=123)
    rf = RandomForest(n_estimators=10, max_features='all', max_depth=2, random_state=123)
    bag.fit(X, y)
    rf.fit(X, y)
    assert np.array_equal(bag.predict(X), rf.predict(X))