
import numpy as np


def get_feature_importance(training_result, top_n=None):
    """
    Extract feature importance from the selected fitted ML pipeline.

    Supports:
    - Random Forest
    - Extra Trees
    - Logistic Regression
    - Linear Regression

    For linear models, absolute coefficients are used.
    For tree models, model feature_importances_ are used.
    """

    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was not successful.")

    pipeline = training_result.get("best_pipeline")

    if pipeline is None:
        raise ValueError("Trained model pipeline not found.")

    if top_n is not None:
        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise TypeError("top_n must be an integer.")

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline preprocessor not found.")

    if "model" not in pipeline.named_steps:
        raise ValueError("Pipeline model not found.")

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Get feature names after preprocessing and encoding
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception as error:
        raise ValueError(
            f"Unable to extract transformed feature names: {error}"
        )

    # -------------------------------------
    # 1. Tree-based feature importance
    # -------------------------------------

    if hasattr(model, "feature_importances_"):

        importances = np.asarray(
            model.feature_importances_,
            dtype=float
        )

        importance_method = "tree_feature_importances"

    # -------------------------------------
    # 2. Linear model coefficients
    # -------------------------------------

    elif hasattr(model, "coef_"):

        coefficients = np.asarray(
            model.coef_,
            dtype=float
        )

        # Binary or single-output regression
        if coefficients.ndim == 1:
            importances = np.abs(coefficients)

        # Multiclass classification or multi-output regression
        else:
            importances = np.mean(
                np.abs(coefficients),
                axis=0
            )

        importance_method = "absolute_model_coefficients"

    else:
        raise ValueError(
            f"Feature importance is not supported for "
            f"{type(model).__name__}."
        )

    if len(feature_names) != len(importances):
        raise ValueError(
            "Feature names and importance values do not match."
        )

    if not np.isfinite(importances).all():
        raise ValueError("Feature importance contains invalid values.")

    total_importance = float(np.sum(importances))

    if total_importance > 0:
        relative_importance = (
            importances / total_importance
        ) * 100
    else:
        relative_importance = np.zeros_like(importances)

    results = []

    for feature_name, importance, percentage in zip(
        feature_names,
        importances,
        relative_importance
    ):

        results.append({
            "feature": str(feature_name),
            "importance": round(float(importance), 6),
            "relative_importance_pct": round(
                float(percentage), 2
            )
        })

    results.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    if top_n is not None:
        results = results[:top_n]

    return {
        "success": True,
        "model_name": training_result["best_model_name"],
        "importance_method": importance_method,
        "feature_count": len(feature_names),
        "returned_feature_count": len(results),
        "feature_importance": results
    }
