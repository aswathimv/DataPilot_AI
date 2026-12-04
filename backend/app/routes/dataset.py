
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.encoders import jsonable_encoder

from app.services.dataset_service import (
    save_uploaded_dataset,
    load_uploaded_dataset,
    save_dataset_metadata,
    get_dataset_metadata,
    save_dataset_eda_report,
    get_dataset_eda_report,
)

from src.dataset_metadata import generate_dataset_metadata
from src.eda import run_eda_analysis


router = APIRouter(
    prefix="/dataset",
    tags=["Dataset Analysis"],
)


# ==========================================================
# 1. DATASET UPLOAD
# ==========================================================

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):

    saved_dataset = None

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in [".csv", ".xlsx", ".xls"]:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and Excel files are supported."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        saved_dataset = save_uploaded_dataset(
            contents,
            file.filename
        )

        df = load_uploaded_dataset(
            saved_dataset["dataset_id"]
        )

        return {
            "success": True,
            "dataset_id": saved_dataset["dataset_id"],
            "filename": saved_dataset["filename"],
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": df.columns.tolist(),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "preview": jsonable_encoder(
                df.head(5).fillna("").to_dict(
                    orient="records"
                )
            )
        }

    except HTTPException:
        if saved_dataset:
            shutil.rmtree(
                saved_dataset["dataset_directory"],
                ignore_errors=True
            )
        raise

    except Exception as e:
        if saved_dataset:
            shutil.rmtree(
                saved_dataset["dataset_directory"],
                ignore_errors=True
            )

        raise HTTPException(
            status_code=400,
            detail=f"Unable to process dataset: {str(e)}"
        )


# ==========================================================
# 2. DATASET METADATA
# ==========================================================

@router.post("/{dataset_id}/metadata")
async def generate_metadata(dataset_id: str):

    try:

        # Check whether metadata already exists.
        try:
            metadata = get_dataset_metadata(dataset_id)

            return {
                "success": True,
                "message": "Existing metadata retrieved.",
                "dataset_id": dataset_id,
                "metadata": metadata
            }

        except FileNotFoundError:
            pass

        # Load uploaded dataset.
        df = load_uploaded_dataset(dataset_id)

        # Generate metadata using Python and Gemini.
        metadata = generate_dataset_metadata(df)

        # Save generated metadata.
        save_dataset_metadata(
            dataset_id,
            metadata
        )

        return {
            "success": True,
            "message": "Dataset metadata generated successfully.",
            "dataset_id": dataset_id,
            "metadata": metadata
        }

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Metadata generation failed: {str(e)}"
        )


# ==========================================================
# 3. AUTOMATED EDA
# ==========================================================

@router.post("/{dataset_id}/eda")
async def generate_dataset_eda(dataset_id: str, refresh: bool = False):

    try:
        if not refresh:
            try:
                existing_report = get_dataset_eda_report(dataset_id)

                return {
                    "success": True,
                    "message": "Existing EDA report retrieved.",
                    "dataset_id": dataset_id,
                    "report": jsonable_encoder(existing_report)
                }
            except FileNotFoundError:
                pass

        # Load the uploaded dataset using its ID.
        df = load_uploaded_dataset(dataset_id)

        # Run the existing reusable EDA workflow.
        eda_report = run_eda_analysis(df, include_ai_insights=True)
        save_dataset_eda_report(dataset_id, eda_report)

        return {
            "success": True,
            "message": "Automated EDA completed successfully.",
            "dataset_id": dataset_id,
            "report": jsonable_encoder(eda_report)
        }

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Automated EDA failed: {str(e)}"
        )
