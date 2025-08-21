"""
Data loading and preprocessing functions for the California housing dataset.
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def load_data(seed=None):
    """
    Load California housing dataset and split into train/test sets.

    Args:
        seed (int): Random seed for reproducibility

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Load dataset
    ds = fetch_california_housing(as_frame=True)
    df = ds.frame.copy()

    # Prepare features and target
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    return X_train, X_test, y_train, y_test
