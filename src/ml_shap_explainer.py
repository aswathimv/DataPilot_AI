
import numpy as np
import shap


def _to_dense(data):
    """Convert sparse or dense transformed data to NumPy."""
    if hasattr(data, "toarray"):
        data = data.toarray()

    return np.asarray(data, dtype=float)


def explain_model(
    training_result,
    prepared_data,
    max_background_samples=40,
    max_explain_samples=10,
    random_state=42
):
    """Generate global and individual SHAP explanations."""

    if not training_result.get("success"):
        raise ValueError("Model training was unsuccessful.")

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was unsuccessful.")

    if max_background_samples < 1 or max_explain_samples < 1:
        raise ValueError("Sample limits must be positive.")

    pipeline = training_result["best_pipeline"]
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    task_type = training_result["task_type"]

    X_train = prepared_data["X_train"]
    X_test = prepared_data["X_test"]

    # Select background and explanation samples
    background_raw = X_train.sample(
        n=min(max_background_samples, len(X_train)),
        random_state=random_state
    )

    explain_raw = X_test.sample(
        n=min(max_explain_samples, len(X_test)),
        random_state=random_state
    )

    # Apply the already-fitted preprocessing pipeline
    background = _to_dense(
        preprocessor.transform(background_raw)
    )

    explain_data = _to_dense(
        preprocessor.transform(explain_raw)
    )

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    # Classification: explain predicted class probabilities
    if task_type in {
        "binary_classification",
        "multiclass_classification"
    }:

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "Classification model must support predict_proba."
            )

        prediction_function = model.predict_proba

        classes = model.classes_

    # Regression: explain predicted numerical values
    elif task_type == "regression":

        prediction_function = model.predict
        classes = None

    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Build SHAP explainer
    explainer = shap.PermutationExplainer(
        prediction_function,
        background,
        feature_names=feature_names,
        seed=random_state
    )

    shap_values = explainer(
        explain_data,
        max_evals=2 * len(feature_names) + 1
    )

    values = np.asarray(shap_values.values)
    base_values = np.asarray(shap_values.base_values)

    predictions = np.asarray(
        prediction_function(explain_data)
    )

    # ---------------------------------
    # Normalize classification output
    # ---------------------------------

    if classes is not None:

        if values.ndim == 2:
            values = values[:, :, np.newaxis]

        if values.ndim != 3:
            raise ValueError("Unexpected classification SHAP shape.")

        class_names = [str(value) for value in classes]

        # Global importance averaged across classes
        global_importance = np.mean(
            np.abs(values),
            axis=(0, 2)
        )

        if base_values.ndim == 1:
            base_values = base_values[:, np.newaxis]

    # ---------------------------------
    # Normalize regression output
    # ---------------------------------

    else:

        if values.ndim == 3 and values.shape[2] == 1:
            values = values[:, :, 0]

        if values.ndim != 2:
            raise ValueError("Unexpected regression SHAP shape.")

        global_importance = np.mean(
            np.abs(values),
            axis=0
        )

        class_names = None

    # ---------------------------------
    # Global feature importance
    # ---------------------------------

    global_results = []

    total_importance = float(global_importance.sum())

    for index, feature in enumerate(feature_names):

        importance = float(global_importance[index])

        percentage = (
            importance / total_importance * 100
            if total_importance > 0
            else 0.0
        )

        global_results.append({
            "feature": feature,
            "mean_absolute_shap": round(importance, 6),
            "importance_percentage": round(percentage, 2)
        })

    global_results.sort(
        key=lambda item: item["mean_absolute_shap"],
        reverse=True
    )

    # ---------------------------------
    # Individual prediction explanations
    # ---------------------------------

    individual_results = []

    for row_index in range(len(explain_data)):

        feature_contributions = []

        for feature_index, feature in enumerate(feature_names):

            if class_names is not None:

                contribution = {
                    class_name: round(
                        float(values[
                            row_index,
                            feature_index,
                            class_index
                        ]),
                        6
                    )
                    for class_index, class_name
                    in enumerate(class_names)
                }

            else:

                contribution = round(
                    float(values[row_index, feature_index]),
                    6
                )

            feature_contributions.append({
                "feature": feature,
                "transformed_value": float(
                    explain_data[row_index, feature_index]
                ),
                "shap_contribution": contribution
            })

        feature_contributions.sort(
            key=lambda item: max(
                (
                    abs(v)
                    for v in item["shap_contribution"].values()
                ),
                default=abs(item["shap_contribution"])
                if isinstance(item["shap_contribution"], (int, float))
                else 0
            ) if isinstance(item["shap_contribution"], dict)
            else abs(item["shap_contribution"]),
            reverse=True
        )

        result = {
            "features": feature_contributions
        }

        if class_names is not None:

            result["predicted_class"] = str(
                model.predict(explain_data[row_index:row_index + 1])[0]
            )

            result["class_probabilities"] = {
                class_name: round(
                    float(predictions[row_index, class_index]),
                    6
                )
                for class_index, class_name in enumerate(class_names)
            }

            result["base_values"] = {
                class_name: float(base_values[row_index, class_index])
                for class_index, class_name in enumerate(class_names)
            }

        else:

            result["predicted_value"] = float(
                predictions[row_index]
            )

            result["base_value"] = float(
                base_values[row_index]
            )

        individual_results.append(result)

    return {
        "success": True,
        "model_name": training_result["best_model_name"],
        "task_type": task_type,
        "explainer": "PermutationExplainer",
        "explained_samples": len(explain_data),
        "global_feature_importance": global_results,
        "individual_explanations": individual_results
    }
