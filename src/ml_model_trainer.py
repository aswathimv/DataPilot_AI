
import numpy as np

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)
from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold,
    KFold
)
from sklearn.pipeline import Pipeline


def _build_candidate_models(task_type, random_state):

    if task_type in {
        "binary_classification",
        "multiclass_classification"
    }:

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=3000,
                random_state=random_state
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            )
        }

    if task_type == "regression":

        return {
            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            ),

            "Extra Trees": ExtraTreesRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            )
        }

    raise ValueError(f"Unsupported task type: {task_type}")


def train_models(
    prepared_data,
    cv=5,
    random_state=42
):
    """
    Train and compare classification or regression models.

    Preprocessing is fitted independently inside each
    cross-validation fold to prevent data leakage.

    The final selected pipeline is fitted using training data.
    The holdout test data is not used for model selection.
    """

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    required_keys = {
        "success",
        "task_type",
        "X_train",
        "y_train",
        "preprocessor"
    }

    missing_keys = required_keys - set(prepared_data)

    if missing_keys:
        raise ValueError(
            f"Missing prepared data fields: {sorted(missing_keys)}"
        )

    if not prepared_data["success"]:
        raise ValueError("ML preprocessing was not successful.")

    if not isinstance(cv, int) or isinstance(cv, bool):
        raise TypeError("cv must be an integer.")

    if cv < 2:
        raise ValueError("cv must be at least 2.")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an integer.")

    X_train = prepared_data["X_train"]
    y_train = prepared_data["y_train"]
    preprocessor = prepared_data["preprocessor"]
    task_type = prepared_data["task_type"]

    if X_train.empty or y_train.empty:
        raise ValueError("Training data cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError("Features and target lengths must match.")

    if y_train.isna().any():
        raise ValueError("Training target contains missing values.")

    # -------------------------------------
    # 1. Configure task-specific validation
    # -------------------------------------

    if task_type in {
        "binary_classification",
        "multiclass_classification"
    }:

        class_counts = y_train.value_counts()

        minimum_class_count = int(class_counts.min())

        if minimum_class_count < 2:
            raise ValueError(
                "Each training class needs at least two samples "
                "for cross-validation."
            )

        actual_cv = min(cv, minimum_class_count)

        cv_strategy = StratifiedKFold(
            n_splits=actual_cv,
            shuffle=True,
            random_state=random_state
        )

        scoring = "f1_weighted"
        optimization_direction = "maximize"

    elif task_type == "regression":

        if len(X_train) < 2:
            raise ValueError(
                "At least two training samples are required."
            )

        actual_cv = min(cv, len(X_train))

        cv_strategy = KFold(
            n_splits=actual_cv,
            shuffle=True,
            random_state=random_state
        )

        scoring = "neg_root_mean_squared_error"
        optimization_direction = "minimize"

    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # -------------------------------------
    # 2. Build candidate models
    # -------------------------------------

    candidate_models = _build_candidate_models(
        task_type,
        random_state
    )

    comparison_results = []

    # -------------------------------------
    # 3. Cross-validation model comparison
    # -------------------------------------

    for model_name, estimator in candidate_models.items():

        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator)
            ]
        )

        scores = cross_validate(
            model_pipeline,
            X_train,
            y_train,
            cv=cv_strategy,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise"
        )

        fold_scores = scores["test_score"]

        mean_score = float(np.mean(fold_scores))

        std_score = float(
            np.std(fold_scores, ddof=1)
        ) if len(fold_scores) > 1 else 0.0

        if task_type == "regression":

            comparison_results.append({
                "model_name": model_name,
                "metric": "RMSE",
                "mean_cv_score": round(-mean_score, 4),
                "std_cv_score": round(std_score, 4)
            })

        else:

            comparison_results.append({
                "model_name": model_name,
                "metric": "F1 Weighted",
                "mean_cv_score": round(mean_score, 4),
                "std_cv_score": round(std_score, 4)
            })

    # -------------------------------------
    # 4. Select the best candidate
    # -------------------------------------

    if task_type == "regression":

        best_result = min(
            comparison_results,
            key=lambda item: item["mean_cv_score"]
        )

    else:

        best_result = max(
            comparison_results,
            key=lambda item: item["mean_cv_score"]
        )

    best_model_name = best_result["model_name"]

    # -------------------------------------
    # 5. Fit selected model on training data
    # -------------------------------------

    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", clone(candidate_models[best_model_name]))
        ]
    )

    best_pipeline.fit(
        X_train,
        y_train
    )

    return {
        "success": True,
        "task_type": task_type,
        "cv_folds": actual_cv,
        "selection_metric": (
            "f1_weighted"
            if task_type != "regression"
            else "RMSE"
        ),
        "optimization_direction": optimization_direction,
        "best_model_name": best_model_name,
        "best_cv_score": best_result["mean_cv_score"],
        "comparison_results": comparison_results,
        "best_pipeline": best_pipeline
    }
