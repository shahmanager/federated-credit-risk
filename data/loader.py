"""
data/loader.py — Dataset Loading and Preprocessing
====================================================
Loads the German Credit Dataset from UCI, applies preprocessing:
  - Column naming
  - Ordinal / one-hot encoding of categorical features
  - Missing value imputation
  - Feature normalization (StandardScaler)
  - Train/Test split

The German Credit dataset (Statlog version) has 1000 samples × 20 features.
Target: 1 = Good credit risk, 2 = Bad credit risk → binarized to {0=good, 1=bad}.

Reference:
  Dua, D. and Graff, C. (2019). UCI Machine Learning Repository.
  http://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)
"""

import os
import io
import logging
import requests
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

logger = logging.getLogger("data.loader")


# ─────────────────────────────────────────────
# German Credit Dataset Column Schema
# ─────────────────────────────────────────────
# The space-separated .data file has NO header row.
GERMAN_COLUMNS = [
    "checking_account",      # A1 - categorical
    "duration",              # A2 - numeric (months)
    "credit_history",        # A3 - categorical
    "purpose",               # A4 - categorical
    "credit_amount",         # A5 - numeric
    "savings_account",       # A6 - categorical
    "employment",            # A7 - categorical
    "installment_rate",      # A8 - numeric (% of disposable income)
    "personal_status_sex",   # A9 - categorical
    "other_debtors",         # A10 - categorical
    "residence_since",       # A11 - numeric
    "property",              # A12 - categorical
    "age",                   # A13 - numeric
    "other_installments",    # A14 - categorical
    "housing",               # A15 - categorical
    "existing_credits",      # A16 - numeric
    "job",                   # A17 - categorical
    "num_dependents",        # A18 - numeric
    "telephone",             # A19 - categorical
    "foreign_worker",        # A20 - categorical
    "credit_risk",           # Target: 1=Good, 2=Bad
]

CATEGORICAL_COLS = [
    "checking_account", "credit_history", "purpose", "savings_account",
    "employment", "personal_status_sex", "other_debtors", "property",
    "other_installments", "housing", "job", "telephone", "foreign_worker",
]

NUMERIC_COLS = [
    "duration", "credit_amount", "installment_rate", "residence_since",
    "age", "existing_credits", "num_dependents",
]


# ─────────────────────────────────────────────
# Download / Load Data
# ─────────────────────────────────────────────
def download_dataset(url: str, save_path: str) -> str:
    """
    Download the German Credit dataset from UCI repository.
    Falls back to local file if download fails.
    """
    if os.path.exists(save_path):
        logger.info(f"Dataset already exists at {save_path}")
        return save_path

    logger.info(f"Downloading German Credit Dataset from:\n  {url}")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        logger.info(f"Dataset saved to {save_path}")
        return save_path
    except Exception as e:
        logger.warning(f"Download failed: {e}")
        return None


def load_raw_data(url: str, save_path: str) -> pd.DataFrame:
    """
    Load the German Credit dataset into a DataFrame.
    Handles both successful download and fallback to synthetic data.
    """
    filepath = download_dataset(url, save_path)

    if filepath and os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath, sep=" ", header=None, names=GERMAN_COLUMNS)
            logger.info(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns")
            return df
        except Exception as e:
            logger.warning(f"Error reading file: {e}, generating synthetic data.")

    # Fallback: generate synthetic data with same schema
    logger.warning("Using synthetic fallback dataset (1000 samples).")
    return generate_synthetic_german_credit(n_samples=1000)


def generate_synthetic_german_credit(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset mimicking German Credit structure.
    Used as fallback if download fails.
    """
    rng = np.random.RandomState(seed)
    data = {}

    # Categorical features (simulate with plausible codes)
    data["checking_account"] = rng.choice(["A11", "A12", "A13", "A14"], n_samples)
    data["credit_history"] = rng.choice(["A30", "A31", "A32", "A33", "A34"], n_samples)
    data["purpose"] = rng.choice(["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A48", "A49", "A410"], n_samples)
    data["savings_account"] = rng.choice(["A61", "A62", "A63", "A64", "A65"], n_samples)
    data["employment"] = rng.choice(["A71", "A72", "A73", "A74", "A75"], n_samples)
    data["personal_status_sex"] = rng.choice(["A91", "A92", "A93", "A94", "A95"], n_samples)
    data["other_debtors"] = rng.choice(["A101", "A102", "A103"], n_samples)
    data["property"] = rng.choice(["A121", "A122", "A123", "A124"], n_samples)
    data["other_installments"] = rng.choice(["A141", "A142", "A143"], n_samples)
    data["housing"] = rng.choice(["A151", "A152", "A153"], n_samples)
    data["job"] = rng.choice(["A171", "A172", "A173", "A174"], n_samples)
    data["telephone"] = rng.choice(["A191", "A192"], n_samples)
    data["foreign_worker"] = rng.choice(["A201", "A202"], n_samples)

    # Numeric features
    data["duration"] = rng.randint(4, 72, n_samples)
    data["credit_amount"] = rng.randint(250, 18000, n_samples)
    data["installment_rate"] = rng.randint(1, 5, n_samples)
    data["residence_since"] = rng.randint(1, 5, n_samples)
    data["age"] = rng.randint(19, 75, n_samples)
    data["existing_credits"] = rng.randint(1, 5, n_samples)
    data["num_dependents"] = rng.randint(1, 3, n_samples)

    # Target: 700 good (1), 300 bad (2) — realistic imbalance
    data["credit_risk"] = rng.choice([1, 2], n_samples, p=[0.7, 0.3])

    return pd.DataFrame(data)


# ─────────────────────────────────────────────
# Preprocessing Pipeline
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
    1. Binarize target (1=Good → 0, 2=Bad → 1)
    2. Handle missing values
    3. One-hot encode categorical columns
    4. StandardScaler on numeric columns
    5. Return (X_array, y_array, scaler, feature_names)
    """
    df = df.copy()

    # 1. Binarize target: 1=Good credit → 0, 2=Bad credit → 1
    df["credit_risk"] = (df["credit_risk"] == 2).astype(int)
    y = df["credit_risk"].values

    # 2. Handle missing values
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # 3. One-hot encode categoricals
    df_encoded = pd.get_dummies(df.drop("credit_risk", axis=1),
                                 columns=CATEGORICAL_COLS,
                                 drop_first=False)

    # 4. StandardScaler on numeric columns (present in encoded df)
    scaler = StandardScaler()
    numeric_present = [c for c in NUMERIC_COLS if c in df_encoded.columns]
    df_encoded[numeric_present] = scaler.fit_transform(df_encoded[numeric_present])

    X = df_encoded.values.astype(np.float32)
    feature_names = df_encoded.columns.tolist()

    logger.info(
        f"Preprocessing complete: X.shape={X.shape}, "
        f"y.shape={y.shape}, positive_rate={y.mean():.3f}"
    )
    return X, y.astype(np.float32), scaler, feature_names


# ─────────────────────────────────────────────
# Train / Test Split
# ─────────────────────────────────────────────
def split_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split to preserve class balance."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    logger.info(
        f"Split: train={X_train.shape[0]}, test={X_test.shape[0]}, "
        f"train_pos_rate={y_train.mean():.3f}, test_pos_rate={y_test.mean():.3f}"
    )
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# PyTorch Dataset + DataLoader
# ─────────────────────────────────────────────
def numpy_to_dataloader(X: np.ndarray, y: np.ndarray,
                         batch_size: int = 32, shuffle: bool = True) -> DataLoader:
    """Convert numpy arrays to a PyTorch DataLoader."""
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # [N, 1]
    dataset = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# ─────────────────────────────────────────────
# Main Loading Entry Point
# ─────────────────────────────────────────────
def load_credit_data(config: dict):
    """
    Full pipeline: download → preprocess → split.
    Returns:
        X_train, X_test, y_train, y_test (numpy arrays)
        train_loader, test_loader (PyTorch DataLoaders)
        input_dim (int): number of features after encoding
    """
    from config import DATA_DIR, DATASET_URL, TEST_SIZE, RANDOM_SEED

    save_path = os.path.join(DATA_DIR, "german.data")
    df = load_raw_data(DATASET_URL, save_path)
    X, y, scaler, feature_names = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y, TEST_SIZE, RANDOM_SEED)

    batch_size = config.get("batch_size", 32)
    train_loader = numpy_to_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
    test_loader = numpy_to_dataloader(X_test, y_test, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    logger.info(f"Input feature dimension: {input_dim}")

    return X_train, X_test, y_train, y_test, train_loader, test_loader, input_dim
