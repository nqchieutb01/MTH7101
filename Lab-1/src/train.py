"""
Model training and evaluation functions for the California housing dataset.
"""

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings


def create_linear_regression_pipeline(max_iter=None):
    """Create a pipeline for linear regression with ElasticNet."""
    model = ElasticNet(max_iter=max_iter)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )
    return pipe


def create_polynomial_regression_pipeline(max_iter=None):
    """Create a pipeline for polynomial regression with ElasticNet."""
    model = ElasticNet(max_iter=max_iter)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )
    return pipe


def create_knn_pipeline(max_iter=None):
    """Create a pipeline for k-NN regression."""
    if max_iter is not None:
        warnings.warn("max_iter is not used for k-NN regression")
    model = KNeighborsRegressor()
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )
    return pipe


def create_pipeline(pipeline_name, max_iter=None):
    if pipeline_name == "linear_regression":
        return create_linear_regression_pipeline(max_iter)
    elif pipeline_name == "polynomial_regression":
        return create_polynomial_regression_pipeline(max_iter)
    elif pipeline_name == "knn":
        return create_knn_pipeline(max_iter)
    else:
        raise ValueError(f"Invalid pipeline name: {pipeline_name}")


def train_model(
    pipeline, param_grid, X_train, y_train, n_splits, scoring, seed=None, n_jobs=None
):
    """
    Train a model using GridSearchCV.

    Args:
        pipeline: sklearn Pipeline
        param_grid: Dictionary of parameters to search
        X_train: Training features
        y_train: Training targets
        cv: Cross-validation splitter
        n_jobs: Number of jobs for parallel processing (defaults to config)

    Returns:
        GridSearchCV: Fitted GridSearchCV object
    """
    cross_validator = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    gscv = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cross_validator,
        n_jobs=n_jobs,
        refit=True,
    )
    gscv.fit(X_train, y_train)
    return gscv


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model on test data.

    Args:
        model: Trained sklearn model
        X_test: Test features
        y_test: Test targets

    Returns:
        dict: Dictionary containing RMSE, MAE, and R2 scores
    """
    y_pred = model.predict(X_test)

    # Calculate metrics
    rmse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return {
        "best_estimator": model.best_estimator_,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "y_pred": y_pred,
    }
