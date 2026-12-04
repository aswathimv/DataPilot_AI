import pandas as pd

from src.target_recommender import recommend_target_columns
from src.target_recommender import confirm_target_column
from src.ml_preprocessing import prepare_ml_data
from src.ml_model_trainer import train_models
from src.ml_evaluation import evaluate_model
from src.ml_explainability import get_feature_importance
from src.ml_shap_explainer import explain_model
from src.ml_model_saver import save_trained_model

def recommend_ml_workflow(
    df,
    metadata=None,
    use_llm=True,
    max_recommendations=5
):
    """
    Generate target-column recommendations before ML training.
    """

    recommendation_report = recommend_target_columns(
        df=df,
        metadata=metadata,
        use_llm=use_llm,
        max_recommendations=max_recommendations
    )

    return recommendation_report

def confirm_ml_workflow_target(
    df,
    recommendation_report,
    selected_column,
    task_type=None
):
    """
    Confirm the user's selected ML target before training.
    """

    confirmation_result = confirm_target_column(
        df=df,
        recommendation_report=recommendation_report,
        selected_column=selected_column,
        task_type=task_type
    )

    return confirmation_result

def prepare_ml_workflow_data(
    df,
    confirmation_result,
    test_size=0.20,
    random_state=42,
    max_categories=None
):
    """
    Prepare the dataset using the confirmed target and task type.
    """

    if not isinstance(confirmation_result, dict):
        raise TypeError("confirmation_result must be a dictionary.")

    if confirmation_result.get("requires_user_confirmation"):
        raise ValueError("Target confirmation is still required.")

    target_column = confirmation_result.get("confirmed_target")
    task_type = confirmation_result.get("task_type")

    if not target_column or not task_type:
        raise ValueError("Confirmed target or task type is missing.")

    prepared_data = prepare_ml_data(
        df=df,
        target_column=target_column,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
        max_categories=max_categories
    )

    return prepared_data

def train_ml_workflow_models(
    prepared_data,
    cv=5,
    random_state=42
):
    """
    Train and compare ML models using prepared data.
    """

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was unsuccessful.")

    training_result = train_models(
        prepared_data=prepared_data,
        cv=cv,
        random_state=random_state
    )

    return training_result

def evaluate_ml_workflow_model(training_result, prepared_data):
    """
    Evaluate the best trained model using test data.
    """
    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was unsuccessful.")

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was unsuccessful.")

    evaluation_result = evaluate_model(
        training_result=training_result,
        prepared_data=prepared_data
    )

    return evaluation_result

def explain_ml_workflow_features(training_result, top_n=None):
    """
    Generate feature importance for the best trained model.
    """
    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was unsuccessful.")

    importance_result = get_feature_importance(
        training_result=training_result,
        top_n=top_n
    )

    return importance_result

def explain_ml_workflow_shap(
    training_result,
    prepared_data,
    max_background_samples=40,
    max_explain_samples=10,
    random_state=42
):
    """
    Generate global and individual SHAP explanations.
    """
    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was unsuccessful.")

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was unsuccessful.")

    shap_result = explain_model(
        training_result=training_result,
        prepared_data=prepared_data,
        max_background_samples=max_background_samples,
        max_explain_samples=max_explain_samples,
        random_state=random_state
    )

    return shap_result

def save_ml_workflow_model(
    training_result,
    prepared_data,
    dataset_id,
    evaluation_result=None
):
    """
    Save the trained ML workflow model and its metadata.
    """
    if not isinstance(training_result, dict):
        raise TypeError("training_result must be a dictionary.")

    if not training_result.get("success"):
        raise ValueError("Model training was unsuccessful.")

    if not isinstance(prepared_data, dict):
        raise TypeError("prepared_data must be a dictionary.")

    if not prepared_data.get("success"):
        raise ValueError("ML preprocessing was unsuccessful.")

    if not dataset_id or not str(dataset_id).strip():
        raise ValueError("A valid dataset_id is required.")

    save_result = save_trained_model(
        training_result=training_result,
        prepared_data=prepared_data,
        dataset_id=dataset_id,
        evaluation_result=evaluation_result
    )

    return save_result

def run_ml_workflow(
    df,
    confirmation_result,
    dataset_id,
    test_size=0.20,
    random_state=42,
    max_categories=None,
    cv=5,
    top_n=None,
    generate_shap=True,
    save_model=True
):
    """
    Execute the complete ML training workflow.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if not isinstance(confirmation_result, dict):
        raise TypeError("confirmation_result must be a dictionary.")

    if confirmation_result.get("requires_user_confirmation"):
        raise ValueError("Target confirmation is required before training.")

    if not confirmation_result.get("confirmed_target"):
        raise ValueError("Confirmed target is missing.")

    if not confirmation_result.get("task_type"):
        raise ValueError("Confirmed task type is missing.")

    if not dataset_id or not str(dataset_id).strip():
        raise ValueError("A valid dataset_id is required.")

    # 1. Preprocessing
    prepared = prepare_ml_workflow_data(
        df=df,
        confirmation_result=confirmation_result,
        test_size=test_size,
        random_state=random_state,
        max_categories=max_categories
    )

    if not prepared.get("success"):
        raise ValueError("ML preprocessing failed.")

    # 2. Model training
    training = train_ml_workflow_models(
        prepared_data=prepared,
        cv=cv,
        random_state=random_state
    )

    if not training.get("success"):
        raise ValueError("Model training failed.")

    # 3. Model evaluation
    evaluation = evaluate_ml_workflow_model(
        training_result=training,
        prepared_data=prepared
    )

    # 4. Feature importance
    importance = explain_ml_workflow_features(
        training_result=training,
        top_n=top_n
    )

    # 5. SHAP explanation
    shap_result = None

    if generate_shap:
        shap_result = explain_ml_workflow_shap(
            training_result=training,
            prepared_data=prepared,
            random_state=random_state
        )

    # 6. Save trained model
    save_result = None

    if save_model:
        save_result = save_ml_workflow_model(
            training_result=training,
            prepared_data=prepared,
            dataset_id=dataset_id,
            evaluation_result=evaluation
        )

    return {
        "success": True,
        "dataset_id": dataset_id,
        "target_column": prepared["target_column"],
        "task_type": prepared["task_type"],
        "preprocessing": prepared,
        "training": training,
        "evaluation": evaluation,
        "feature_importance": importance,
        "shap_explanation": shap_result,
        "model_saving": save_result
    }