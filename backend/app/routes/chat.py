
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.dataset_service import load_uploaded_dataset
from src.llm_tool_service import ask_dataset_question


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["AI Assistant"],
)


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )


@router.post("/{dataset_id}")
async def chat_with_dataset(
    dataset_id: str,
    request: ChatRequest
):
    try:
        logger.info("========== CHAT REQUEST START ==========")
        logger.info("Dataset ID: %s", dataset_id)
        logger.info("Question: %s", request.question)

        # STEP 1: Verify the imported AI service.

        logger.info(
            "AI service module: %s",
            ask_dataset_question.__code__.co_filename
        )

        # STEP 2: Load the uploaded dataset.

        df = load_uploaded_dataset(dataset_id)

        logger.info(
            "Dataset loaded successfully. Shape: %s",
            df.shape
        )

        logger.info(
            "Dataset columns: %s",
            df.columns.tolist()
        )

        # STEP 3: Send the question to the AI service.

        result = ask_dataset_question(
            df=df,
            question=request.question,
            dataset_id=dataset_id
        )

        logger.info(
            "AI service returned. Success: %s",
            result.get("success")
        )

        logger.info(
            "Tool called: %s",
            result.get("tool_called")
        )

        logger.info(
            "Tool requests: %s",
            result.get(
                "tool_requests",
                result.get("tool_request")
            )
        )

        # STEP 4: Handle unsuccessful responses.

        if not result.get("success", False):

            error_message = result.get(
                "error",
                "AI Assistant could not answer the question."
            )

            logger.error(
                "AI service error: %s",
                error_message
            )

            raise HTTPException(
                status_code=500,
                detail=error_message
            )

        # STEP 5: Support both singular and plural result formats.

        tool_requests = result.get(
            "tool_requests",
            [result["tool_request"]]
            if result.get("tool_request")
            else []
        )

        analysis_results = result.get(
            "analysis_results",
            [result["analysis_result"]]
            if result.get("analysis_result")
            else []
        )

        logger.info(
            "Analysis results received: %s",
            len(analysis_results)
        )

        logger.info("========== CHAT REQUEST COMPLETE ==========")

        # STEP 6: Return the response to React.

        return {
            "success": True,
            "dataset_id": dataset_id,
            "answer": result.get("answer"),
            "tool_called": result.get("tool_called", False),
            "tool_requests": tool_requests,
            "analysis_results": analysis_results,

            # Backward compatibility with the existing frontend.
            "tool_request": (
                tool_requests[0]
                if tool_requests
                else None
            ),
            "analysis_result": (
                analysis_results[0]
                if analysis_results
                else None
            ),

            "retrieval_error": result.get("retrieval_error"),
            "fallback_used": result.get("fallback_used", False)
        }

    except HTTPException:
        raise

    except FileNotFoundError as error:
        logger.exception("Dataset file not found")

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:
        logger.exception("Invalid chat request or analysis value")

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        logger.exception("Unexpected AI Assistant error")

        raise HTTPException(
            status_code=500,
            detail=f"AI Assistant failed: {str(error)}"
        )
