"""Command-line interface for training and evaluating ensemble methods."""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_adult_data, preprocess_adult, train_test_split_data
from src.decision_tree import DecisionTree
from src.bagging import BaggingClassifier
from src.random_forest import RandomForest
from src.utils import accuracy

def main():
    parser = argparse.ArgumentParser(description="Ensemble methods from scratch on Adult dataset.")
    parser.add_argument("--model", type=str, default="dt", choices=["dt", "bagging", "rf"],
                        help="Model to train: dt (decision tree), bagging, rf (random forest)")
    parser.add_argument("--n_estimators", type=int, default=50, help="Number of trees (for bagging/rf)")
    parser.add_argument("--max_depth", type=int, default=10, help="Maximum depth of trees")
    parser.add_argument("--min_samples_split", type=int, default=20, help="Minimum samples to split a node")
    parser.add_argument("--max_features", type=str, default="sqrt", help="Number of features to consider for split (rf only)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of test set")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("Loading Adult dataset...")
    df = load_adult_data()
    X, y, _ = preprocess_adult(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=args.test_size,
                                                              random_state=args.random_state)

    print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")

    if args.model == "dt":
        model = DecisionTree(max_depth=args.max_depth, min_samples_split=args.min_samples_split)
        print("Training Decision Tree...")
    elif args.model == "bagging":
        model = BaggingClassifier(n_estimators=args.n_estimators,
                                  max_depth=args.max_depth,
                                  min_samples_split=args.min_samples_split,
                                  random_state=args.random_state)
        print(f"Training Bagging with {args.n_estimators} trees...")
    else:
        model = RandomForest(n_estimators=args.n_estimators,
                             max_features=args.max_features,
                             max_depth=args.max_depth,
                             min_samples_split=args.min_samples_split,
                             random_state=args.random_state)
        print(f"Training Random Forest with {args.n_estimators} trees...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()