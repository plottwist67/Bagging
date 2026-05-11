"""Data loading and preprocessing for Adult dataset."""
import os
import pandas as pd
import numpy as np
from urllib.request import urlretrieve
from sklearn.model_selection import train_test_split

def load_adult_data(data_dir="data"):
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]
    os.makedirs(data_dir, exist_ok=True)
    data_path = os.path.join(data_dir, "adult.data")
    if not os.path.exists(data_path):
        urlretrieve(url, data_path)
    df = pd.read_csv(data_path, names=column_names, skipinitialspace=True, na_values="?")
    return df

def preprocess_adult(df):
    y = (df['income'].str.strip() == '>50K').astype(int).values
    X_raw = df.drop('income', axis=1)
    cat_cols = X_raw.select_dtypes(include=['object']).columns
    for col in cat_cols:
        mode_val = X_raw[col].mode()[0]
        X_raw[col] = X_raw[col].fillna(mode_val)
    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)
    X = X_encoded.values.astype(np.float64)
    feature_names = X_encoded.columns.tolist()
    return X, y, feature_names

def train_test_split_data(X, y, test_size=0.2, random_state=42, stratify=True):
    if stratify:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    else:
        return train_test_split(X, y, test_size=test_size, random_state=random_state)