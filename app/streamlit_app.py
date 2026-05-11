"""Streamlit web application for Bagging demonstration with detailed visualizations."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from collections import Counter

from src.preprocessing import load_adult_data, preprocess_adult, train_test_split_data
from src.decision_tree import DecisionTree
from src.bagging import BaggingClassifier
from src.random_forest import RandomForest
from src.utils import accuracy

# ---------- Helper: simple text tree ----------
def plot_tree_text(tree, feature_names, max_depth=3):
    lines = []
    def _print(node, depth=0, prefix=""):
        if depth > max_depth:
            return
        if node.is_leaf():
            lines.append(f"{prefix}-> Leaf: class {node.value}")
        else:
            feat = feature_names[node.feature] if node.feature < len(feature_names) else f"feature_{node.feature}"
            lines.append(f"{prefix}-> {feat} <= {node.threshold:.4f}")
            _print(node.left, depth+1, prefix + "  L:")
            _print(node.right, depth+1, prefix + "  R:")
    _print(tree.root)
    return "\n".join(lines)

# ---------- Feature importance (split count) ----------
def compute_feature_importance(trees, feature_names):
    importance = np.zeros(len(feature_names))
    for tree in trees:
        def accumulate(node):
            if node.is_leaf():
                return
            importance[node.feature] += 1
            accumulate(node.left)
            accumulate(node.right)
        accumulate(tree.root)
    if np.sum(importance) > 0:
        importance /= np.sum(importance)
    return importance

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Bagging from Scratch", layout="wide")
st.title("Bagging of Decision Trees – from Scratch")
st.markdown("""
This app demonstrates **Bagging (Bootstrap Aggregating)** implemented entirely from scratch.
- Select model and hyperparameters
- Train and see detailed results
- Explore which trees vote for which class
- Visualize tree structure (text)
""")

# Sidebar
st.sidebar.header("Model Parameters")
model_type = st.sidebar.selectbox("Model", ["Decision Tree", "Bagging", "Random Forest (bonus)"])
test_size = st.sidebar.slider("Test set proportion", 0.1, 0.4, 0.2, 0.05)
max_depth = st.sidebar.slider("Max depth", 1, 20, 10)
min_samples_split = st.sidebar.slider("Min samples to split", 2, 50, 20)

if model_type in ["Bagging", "Random Forest (bonus)"]:
    n_estimators = st.sidebar.slider("Number of trees", 10, 200, 20, 10)
else:
    n_estimators = 1

if model_type == "Random Forest (bonus)":
    max_features = st.sidebar.selectbox("Max features", ["sqrt", "all"])
else:
    max_features = "sqrt"

random_state = 42

# Load data (cached)
@st.cache_data
def get_data():
    df = load_adult_data()
    X, y, feat_names = preprocess_adult(df)
    return X, y, feat_names

X, y, feature_names = get_data()

# Split
X_train, X_test, y_train, y_test = train_test_split_data(
    X, y, test_size=test_size, random_state=random_state, stratify=True
)

st.sidebar.markdown("---")
st.sidebar.info(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}, Features: {X.shape[1]}")

# Initialize session state for model and predictions
if 'trained' not in st.session_state:
    st.session_state.trained = False
    st.session_state.model = None
    st.session_state.y_pred = None
    st.session_state.trees = []
    st.session_state.accuracy = None

# Train button
if st.sidebar.button("Train Model"):
    with st.spinner("Training... this may take a while for many trees."):
        if model_type == "Decision Tree":
            model = DecisionTree(max_depth=max_depth, min_samples_split=min_samples_split)
            model.fit(X_train, y_train)
            trees = [model]
        elif model_type == "Bagging":
            model = BaggingClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                      min_samples_split=min_samples_split, random_state=random_state)
            model.fit(X_train, y_train)
            trees = model.trees
        else:  # Random Forest
            model = RandomForest(n_estimators=n_estimators, max_features=max_features,
                                 max_depth=max_depth, min_samples_split=min_samples_split,
                                 random_state=random_state)
            model.fit(X_train, y_train)
            trees = model.trees

        y_pred = model.predict(X_test)
        acc = accuracy(y_test, y_pred)

        # Store in session state
        st.session_state.trained = True
        st.session_state.model = model
        st.session_state.y_pred = y_pred
        st.session_state.trees = trees
        st.session_state.accuracy = acc
        st.session_state.model_type = model_type
        st.session_state.n_estimators = n_estimators
        st.session_state.max_depth = max_depth
        st.session_state.min_samples_split = min_samples_split
        st.session_state.test_size = test_size

# Display results if trained
if st.session_state.trained:
    acc = st.session_state.accuracy
    y_pred = st.session_state.y_pred
    trees = st.session_state.trees
    model_type = st.session_state.model_type

    st.success(f"**Test accuracy: {acc:.4f}**")
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["≤50K", ">50K"])
    disp.plot(ax=ax_cm, cmap="Blues")
    st.pyplot(fig_cm)
    plt.close(fig_cm)

    # Classification Report
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=["≤50K", ">50K"], output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(4))

    # Feature Importance (for ensemble)
    if model_type != "Decision Tree" and len(trees) > 1:
        st.subheader("Feature Importance (split frequency)")
        importance = compute_feature_importance(trees, feature_names)
        indices = np.argsort(importance)[-15:]
        fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
        ax_fi.barh(np.array(feature_names)[indices], importance[indices], color='teal')
        ax_fi.set_xlabel("Importance")
        ax_fi.set_title("Top 15 Features")
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    # Tree visualization
    st.subheader("Visualize a single tree (text representation)")
    if len(trees) > 1:
        tree_idx = st.number_input(f"Tree index (0..{len(trees)-1})", min_value=0, max_value=len(trees)-1, value=0, step=1)
    else:
        tree_idx = 0
        st.write("Only one tree available.")
    if trees:
        tree_text = plot_tree_text(trees[tree_idx], feature_names, max_depth=4)
        st.text(tree_text[:5000] + ("..." if len(tree_text) > 5000 else ""))

    # Voting breakdown (only for ensemble)
    if model_type != "Decision Tree" and len(trees) > 1:
        st.subheader("Voting Breakdown (select test samples)")
        sample_idx = st.multiselect("Select test sample indices", options=list(range(min(20, len(X_test)))),
                                    default=[0,1,2,3,4])
        if sample_idx:
            for idx in sample_idx:
                st.write(f"**Sample {idx}** – True label: {y_test[idx]}")
                preds = np.array([tree.predict(X_test[idx:idx+1])[0] for tree in trees])
                vote_counts = Counter(preds)
                st.write(f"Votes: 0 (≤50K): {vote_counts[0]}, 1 (>50K): {vote_counts[1]}")
                st.write(f"Majority prediction: {st.session_state.model.predict(X_test[idx:idx+1])[0]}")
                st.write("---")

    # Bagging convergence plot (only when Bagging is selected and more than 1 tree)
    if model_type == "Bagging" and st.session_state.n_estimators > 1:
        st.subheader("Effect of number of trees (Bagging convergence)")
        n_range = list(range(1, min(st.session_state.n_estimators+1, 101), max(1, st.session_state.n_estimators//10)))
        train_scores = []
        test_scores = []
        progress = st.progress(0)
        for i, n in enumerate(n_range):
            bag = BaggingClassifier(n_estimators=n, max_depth=st.session_state.max_depth,
                                    min_samples_split=st.session_state.min_samples_split, random_state=random_state)
            bag.fit(X_train, y_train)
            train_scores.append(accuracy(y_train, bag.predict(X_train)))
            test_scores.append(accuracy(y_test, bag.predict(X_test)))
            progress.progress((i+1)/len(n_range))
        fig_conv, ax_conv = plt.subplots()
        ax_conv.plot(n_range, train_scores, 'o-', label='Train')
        ax_conv.plot(n_range, test_scores, 's-', label='Test')
        ax_conv.set_xlabel("Number of trees")
        ax_conv.set_ylabel("Accuracy")
        ax_conv.set_title("Bagging Convergence")
        ax_conv.legend()
        ax_conv.grid(True)
        st.pyplot(fig_conv)
        plt.close(fig_conv)

    # Download predictions
    results_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    st.download_button("Download predictions (CSV)", results_df.to_csv(index=False), "predictions.csv", "text/csv")

st.sidebar.markdown("---")
st.sidebar.markdown("**Implementation details**")
st.sidebar.markdown("""
- Decision Tree: CART, Gini impurity
- Bagging: bootstrap + majority vote
- Random Forest: adds random feature selection
- All from scratch (NumPy only)
""")