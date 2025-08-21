"""Make `src` a Python package for notebook imports.

Students: place your reusable logic in modules alongside this file
and import them from the notebook (see README for examples).
"""

# Import main functions from data module
from .data import load_data

# Import main functions from train module
from .train import (
    create_pipeline,
    create_linear_regression_pipeline,
    create_polynomial_regression_pipeline,
    create_knn_pipeline,
    train_model,
    evaluate_model,
)

# Import utility functions from utils module
from .utils import set_seed, plot_residuals, plot_predicted_vs_true

# Define what gets imported with "from src import *"
__all__ = [
    # Data functions
    "load_data",
    # Training functions
    "create_pipeline",
    "create_linear_regression_pipeline", 
    "create_polynomial_regression_pipeline",
    "create_knn_pipeline",
    "train_model",
    "evaluate_model",
    # Utility functions
    "set_seed",
    "plot_residuals",
    "plot_predicted_vs_true",
]
