"""Ensemble methods from scratch: Decision Tree, Bagging, Random Forest."""
from .decision_tree import DecisionTree
from .bagging import BaggingClassifier
from .random_forest import RandomForest
from .preprocessing import load_adult_data, preprocess_adult, train_test_split_data
from .utils import accuracy

__all__ = [
    "DecisionTree",
    "BaggingClassifier",
    "RandomForest",
    "load_adult_data",
    "preprocess_adult",
    "train_test_split_data",
    "accuracy",
]