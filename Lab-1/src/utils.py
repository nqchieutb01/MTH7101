"""
Utility functions for the California housing experiment.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def plot_residuals(y_true, y_pred, title="Residuals"):
    """Plot residuals."""
    residuals = y_true - y_pred
    plt.figure()
    plt.hist(residuals, bins=40)
    plt.title(title)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join("figures", "residuals.png"))
    plt.show()


def plot_predicted_vs_true(y_true, y_pred, title="Predicted vs True"):
    """Plot predicted vs true."""
    plt.figure()
    plt.scatter(y_true, y_pred, s=6)
    plt.title(title)
    plt.xlabel("True")
    plt.ylabel("Pred")
    plt.tight_layout()
    plt.savefig(os.path.join("figures", "pred_vs_true.png"))
    plt.show()
