"""Machine learning package prediction using Scikit-learn linear regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from modules.analysis import get_placed_records

MIN_TRAINING_SAMPLES = 10


@dataclass
class PackagePredictionModel:
    """Container for trained regression model, metrics, and evaluation outputs."""

    success: bool
    error_message: str | None = None
    model: LinearRegression | None = None
    mae: float | None = None
    r2: float | None = None
    train_count: int = 0
    test_count: int = 0
    slope: float = 0.0
    intercept: float = 0.0
    cgpa_min: float = 0.0
    cgpa_max: float = 10.0
    comparison_df: pd.DataFrame | None = None
    all_placed_df: pd.DataFrame | None = None


def train_package_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PackagePredictionModel:
    """Train a linear regression model predicting Package from CGPA."""
    if df is None or df.empty:
        return PackagePredictionModel(
            success=False,
            error_message="No placement records are available to train the prediction model.",
        )

    placed = get_placed_records(df)
    if len(placed) < MIN_TRAINING_SAMPLES:
        return PackagePredictionModel(
            success=False,
            error_message=(
                f"Insufficient placed records for reliable model training and evaluation "
                f"({len(placed)} available, minimum {MIN_TRAINING_SAMPLES} required). "
                f"Lower the CGPA filter or upload a larger dataset."
            ),
        )

    if placed["CGPA"].nunique() < 2:
        return PackagePredictionModel(
            success=False,
            error_message=(
                "At least two distinct CGPA values are required to fit a regression model."
            ),
        )

    if not 0.1 <= test_size <= 0.4:
        return PackagePredictionModel(
            success=False,
            error_message="Test split ratio must be between 0.10 and 0.40.",
        )

    X = placed[["CGPA"]].values
    y = placed["Package"].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        placed.index.values,
        test_size=test_size,
        random_state=random_state,
    )

    if len(X_test) < 2 or len(np.unique(X_train)) < 2:
        return PackagePredictionModel(
            success=False,
            error_message=(
                "The train/test split does not contain enough distinct samples to evaluate "
                "regression metrics reliably."
            ),
        )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred)) if len(np.unique(y_test)) > 1 else 0.0

    test_subset = placed.loc[idx_test].copy()
    comparison_df = pd.DataFrame(
        {
            "Branch": test_subset["Branch"].values,
            "Company": test_subset["Company"].values,
            "CGPA": np.round(X_test.ravel(), 2),
            "Actual_Package": np.round(y_test, 2),
            "Predicted_Package": np.round(np.maximum(y_pred, 0.0), 2),
        }
    )
    comparison_df["Absolute_Error"] = np.round(
        np.abs(comparison_df["Actual_Package"] - comparison_df["Predicted_Package"]), 2
    )
    comparison_df = comparison_df.sort_values(by="CGPA").reset_index(drop=True)

    return PackagePredictionModel(
        success=True,
        model=model,
        mae=round(mae, 2),
        r2=round(r2, 3),
        train_count=int(len(X_train)),
        test_count=int(len(X_test)),
        slope=round(float(model.coef_[0]), 3),
        intercept=round(float(model.intercept_), 3),
        cgpa_min=round(float(placed["CGPA"].min()), 2),
        cgpa_max=round(float(placed["CGPA"].max()), 2),
        comparison_df=comparison_df,
        all_placed_df=placed.copy(),
    )


def predict_package_for_cgpa(
    model_result: PackagePredictionModel, cgpa_value: float
) -> dict[str, float | str | bool]:
    """Predict estimated package for a user-supplied CGPA with input validation."""
    if not model_result.success or model_result.model is None:
        raise ValueError(
            model_result.error_message or "Prediction model is not trained."
        )

    try:
        cgpa = float(cgpa_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Please enter a valid numeric CGPA value.") from exc

    if np.isnan(cgpa) or np.isinf(cgpa):
        raise ValueError("CGPA must be a finite number.")

    if cgpa < 0.0 or cgpa > 10.0:
        raise ValueError("CGPA must be between 0.00 and 10.00.")

    raw_prediction = float(model_result.model.predict(np.array([[cgpa]]))[0])
    was_clamped = raw_prediction < 0.0
    estimated_package = round(max(raw_prediction, 0.0), 2)
    out_of_range = cgpa < model_result.cgpa_min or cgpa > model_result.cgpa_max

    return {
        "cgpa": round(cgpa, 2),
        "estimated_package": estimated_package,
        "was_clamped": was_clamped,
        "out_of_training_range": out_of_range,
        "mae": model_result.mae or 0.0,
    }
