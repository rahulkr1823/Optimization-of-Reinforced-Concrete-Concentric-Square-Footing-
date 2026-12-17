"""
Machine Learning Pipeline for Concentric Square Footing Optimization.
Trains, evaluates, and compares:
1. Artificial Neural Network (ANN - MLPRegressor)
2. Random Forest (RF - RandomForestRegressor)
3. Decision Tree (DT - DecisionTreeRegressor)

Identifies the best performing algorithm based on multi-target R² and error metrics.
"""

import time
from pathlib import Path
from typing import Dict, Any, List
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.dataset_generator import FIXED_FEATURE_COLUMNS, FULL_FEATURE_COLUMNS, TARGET_COLUMNS


MODEL_NAMES = [
    "Artificial Neural Network (ANN)",
    "Random Forest (RF)",
    "Decision Tree (DT)",
]


def _detect_feature_columns(df: pd.DataFrame) -> List[str]:
    """Use full feature set if SBC/fck/fy vary, otherwise use varying features."""
    varying_full = [
        col for col in FULL_FEATURE_COLUMNS
        if col in df.columns and df[col].nunique() > 1
    ]
    if len(varying_full) >= 2:
        return varying_full
    return [col for col in FIXED_FEATURE_COLUMNS if col in df.columns]


def _build_models(random_state: int = 42) -> Dict[str, Any]:
    ann = TransformedTargetRegressor(
        regressor=Pipeline([
            ("scaler_x", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                max_iter=1200,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=25,
                random_state=random_state,
            )),
        ]),
        transformer=StandardScaler(),
    )

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )

    dt = DecisionTreeRegressor(
        max_depth=14,
        min_samples_leaf=3,
        random_state=random_state,
    )

    return {
        "Artificial Neural Network (ANN)": ann,
        "Random Forest (RF)": rf,
        "Decision Tree (DT)": dt,
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_cols: List[str]) -> Dict[str, Any]:
    per_target = {}
    r2_list = []
    mape_list = []

    for idx, col in enumerate(target_cols):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        r2 = float(r2_score(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        denom = np.where(np.abs(yt) > 1e-6, np.abs(yt), 1e-6)
        mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)

        per_target[col] = {
            "R2": round(r2, 5),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "MAPE_pct": round(mape, 3),
        }
        r2_list.append(r2)
        mape_list.append(mape)

    return {
        "mean_R2": round(float(np.mean(r2_list)), 5),
        "mean_MAPE_pct": round(float(np.mean(mape_list)), 3),
        "per_target": per_target,
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save_path: str | Path | None = None,
) -> Dict[str, Any]:
    """
    Train ANN, Random Forest, and Decision Tree on `df`, evaluate on held-out test set,
    identify the best performing model, and optionally save the bundle.
    """
    feature_cols = _detect_feature_columns(df)
    target_cols = [c for c in TARGET_COLUMNS if c in df.columns]

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_cols].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models = _build_models(random_state=random_state)
    results: Dict[str, Any] = {
        "feature_columns": feature_cols,
        "target_columns": target_cols,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {},
        "metrics": {},
        "predictions": {},
        "feature_importances": {},
        "y_test": y_test,
        "X_test": X_test,
    }

    best_model_name = None
    best_r2 = -float("inf")

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        metrics = _compute_metrics(y_test, y_pred, target_cols)
        metrics["train_time_s"] = round(train_time_s, 3)
        metrics["infer_time_ms"] = round(infer_time_ms, 3)

        results["models"][name] = model
        results["metrics"][name] = metrics
        results["predictions"][name] = y_pred

        if hasattr(model, "feature_importances_"):
            results["feature_importances"][name] = dict(
                zip(feature_cols, [round(float(v), 4) for v in model.feature_importances_])
            )

        if metrics["mean_R2"] > best_r2:
            best_r2 = metrics["mean_R2"]
            best_model_name = name

    results["best_model_name"] = best_model_name

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(results, save_path)

    return results


def predict_with_model(
    bundle: Dict[str, Any],
    model_name: str,
    input_dict: Dict[str, float],
) -> Dict[str, float]:
    """Predict optimal footing outputs for a single design input dictionary."""
    feature_cols = bundle["feature_columns"]
    target_cols = bundle["target_columns"]
    model = bundle["models"][model_name]

    x_row = np.array([[float(input_dict[col]) for col in feature_cols]], dtype=float)
    y_hat = model.predict(x_row)[0]

    return {col: float(val) for col, val in zip(target_cols, y_hat)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "footing_dataset.csv"
    model_path = root / "models" / "ml_bundle.joblib"

    df_data = pd.read_csv(data_path)
    bundle = train_and_evaluate_models(df_data, save_path=model_path)

    print(f"Best Performing Model: {bundle['best_model_name']}")
    for m_name, m_metrics in bundle["metrics"].items():
        print(f"\n--- {m_name} ---")
        print(f"Mean R²: {m_metrics['mean_R2']} | Mean MAPE: {m_metrics['mean_MAPE_pct']}% | Train: {m_metrics['train_time_s']}s")
        for t_col, t_met in m_metrics["per_target"].items():
            print(f"  {t_col:18s}: R²={t_met['R2']:.5f}, RMSE={t_met['RMSE']:.4f}, MAE={t_met['MAE']:.4f}, MAPE={t_met['MAPE_pct']:.2f}%")
