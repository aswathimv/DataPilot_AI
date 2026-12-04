
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from app.services.dataset_service import (
    load_uploaded_dataset,
    get_dataset_metadata,
)

from src.ml_workflow import (
    recommend_ml_workflow,
    confirm_ml_workflow_target,
    run_ml_workflow,
)

from src.ml_prediction_service import predict_dataset


router = APIRouter(
    prefix="/ml",
    tags=["Machine Learning"],
)


# Store recommendation reports separately for each dataset.
# These are temporary and will be regenerated after a backend restart.
recommendation_cache = {}


class ConfirmTargetRequest(BaseModel):
    selected_column: str = Field(..., min_length=1)
    task_type: str | None = None


class TrainModelRequest(BaseModel):
    selected_column: str = Field(..., min_length=1)
    task_type: str = Field(..., min_length=1)
    test_size: float = Field(default=0.20, gt=0.05, lt=0.5)
    cv: int = Field(default=5, ge=2, le=10)
    generate_shap: bool = True
    save_model: bool = True


class PredictionRequest(BaseModel):
    rows: list[dict] = Field(..., min_length=1)
    include_probabilities: bool = True


def make_json_safe(value):
    """Convert Python, NumPy and pandas objects into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, pd.DataFrame):
        return make_json_safe(
            value.replace({np.nan: None}).to_dict(orient="records")
        )

    if isinstance(value, pd.Series):
        return make_json_safe(value.tolist())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if value is None or isinstance(value, (str, int)):
        return value

    return str(value)


def get_dataset_and_recommendations(dataset_id):
    """Retrieve the dataset and its current recommendation report."""

    df = load_uploaded_dataset(dataset_id)

    report = recommendation_cache.get(dataset_id)

    if report is None:
        metadata = None

        try:
            metadata = get_dataset_metadata(dataset_id)
        except FileNotFoundError:
            pass

        report = recommend_ml_workflow(
            df=df,
            metadata=metadata,
            use_llm=True,
            max_recommendations=5,
        )

        recommendation_cache[dataset_id] = report

    return df, report


# ==========================================================
# 1. TARGET RECOMMENDATIONS
# ==========================================================

@router.post("/{dataset_id}/recommendations")
def get_ml_recommendations(dataset_id: str):

    try:
        df = load_uploaded_dataset(dataset_id)

        metadata = None

        try:
            metadata = get_dataset_metadata(dataset_id)
        except FileNotFoundError:
            pass

        report = recommend_ml_workflow(
            df=df,
            metadata=metadata,
            use_llm=True,
            max_recommendations=5,
        )

        recommendation_cache[dataset_id] = report

        return {
            "success": True,
            "dataset_id": dataset_id,
            "recommendations": make_json_safe(report),
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Target recommendation failed: {str(error)}",
        )


# ==========================================================
# 2. CONFIRM TARGET
# ==========================================================

@router.post("/{dataset_id}/confirm")
def confirm_ml_target(
    dataset_id: str,
    request: ConfirmTargetRequest,
):

    try:
        df, report = get_dataset_and_recommendations(dataset_id)

        confirmation = confirm_ml_workflow_target(
            df=df,
            recommendation_report=report,
            selected_column=request.selected_column,
            task_type=request.task_type,
        )

        return {
            "success": True,
            "dataset_id": dataset_id,
            "confirmation": make_json_safe(confirmation),
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Target confirmation failed: {str(error)}",
        )


# ==========================================================
# 3. MODEL TRAINING AND EVALUATION
# ==========================================================

@router.post("/{dataset_id}/train")
def train_ml_model(
    dataset_id: str,
    request: TrainModelRequest,
):

    try:
        df, report = get_dataset_and_recommendations(dataset_id)

        confirmation = confirm_ml_workflow_target(
            df=df,
            recommendation_report=report,
            selected_column=request.selected_column,
            task_type=request.task_type,
        )

        result = run_ml_workflow(
            df=df,
            confirmation_result=confirmation,
            dataset_id=dataset_id,
            test_size=request.test_size,
            cv=request.cv,
            generate_shap=request.generate_shap,
            save_model=request.save_model,
        )

        preprocessing = result["preprocessing"]
        training = result["training"]

        response = {
            "success": True,
            "dataset_id": dataset_id,
            "target_column": result["target_column"],
            "task_type": result["task_type"],

            "preprocessing": {
                "train_rows": preprocessing["train_rows"],
                "test_rows": preprocessing["test_rows"],
                "feature_columns": preprocessing["feature_columns"],
                "numerical_columns": preprocessing["numerical_columns"],
                "categorical_columns": preprocessing["categorical_columns"],
                "excluded_columns": preprocessing["excluded_columns"],
                "warnings": preprocessing["warnings"],
            },

            "training": {
                "best_model_name": training["best_model_name"],
                "best_cv_score": training["best_cv_score"],
                "selection_metric": training["selection_metric"],
                "cv_folds": training["cv_folds"],
                "comparison_results": training["comparison_results"],
            },

            "evaluation": result["evaluation"],
            "feature_importance": result["feature_importance"],
            "shap_explanation": result["shap_explanation"],
            "model_saving": result["model_saving"],
        }

        return make_json_safe(response)

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model training failed: {str(error)}",
        )


# ==========================================================
# 4. PREDICTIONS USING SAVED MODEL
# ==========================================================

@router.post("/{dataset_id}/predict")
def predict_with_ml_model(
    dataset_id: str,
    request: PredictionRequest,
):

    try:
        prediction_df = pd.DataFrame(request.rows)

        result = predict_dataset(
            dataset_id=dataset_id,
            new_data=prediction_df,
            include_probabilities=request.include_probabilities,
        )

        return make_json_safe(result)

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except TypeError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
