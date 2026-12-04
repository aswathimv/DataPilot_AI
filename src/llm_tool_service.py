
import json
import re

from google.genai import types

from src.data_inspection import identify_column_roles
from src.llm_service import get_gemini_client
from src.rag_retriever import retrieve_relevant_documents
from src.tool_router import route_tool_request


MODEL_NAME = "gemini-3.5-flash-lite"


def _requires_analysis_tool(question):
    """Return True when a question requires a Python analysis tool."""

    calculation_terms = [
        "calculate", "compute", "average", "mean", "median",
        "sum", "minimum", "maximum", "standard deviation",
        "standard deviation", "std", "correlation", "correlate",
        "most frequent", "most common", "frequency",
        "value counts", "percentage", "percentages",
        "unique count", "variance", "quartile",
        "datetime", "date time", "date column", "date columns",
        "datetime column", "datetime columns", "date-related",
        "date related", "time column", "time columns",
        "date range", "earliest date", "latest date", "date features",
        "month", "monthly", "year", "yearly",
        "weekday", "daily", "weekly",
        "invoice date", "date distribution",
        "month distribution", "year distribution",
        "highest month", "lowest month",
        "busiest month", "busiest day"
    ]

    question = question.lower()

    return any(
        re.search(
            rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])",
            question
        )
        for term in calculation_terms
    )


def _is_datetime_discovery_question(question):
    """Detect questions asking whether the dataset has date/time columns."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        " ",
        question.lower()
    ).strip()

    patterns = [
        r"\b(datetime|date time) columns?\b",
        r"\b(date|time) columns?\b",
        r"\b(any|are there|does this dataset have|do we have)\b.{0,60}\b(datetime|date|time)\b.{0,40}\bcolumns?\b",
        r"\b(which|what) columns?\b.{0,50}\b(datetime|date|time)\b",
        r"\b(columns?)\b.{0,40}\b(datetime|date time)\b",
        r"\b(is there|are there)\b.{0,40}\b(date|datetime|time)\b",
    ]

    return any(
        re.search(pattern, normalized)
        for pattern in patterns
    )


def _find_exact_column_mentions(df, question):
    """Find exact dataset column names mentioned in a question."""

    normalized_question = question.lower()
    matches = []

    for column in df.columns:
        column_name = str(column).strip()

        if not column_name:
            continue

        pattern = (
            rf"(?<![a-z0-9_])"
            rf"{re.escape(column_name.lower())}"
            rf"(?![a-z0-9_])"
        )

        if re.search(pattern, normalized_question):
            matches.append(column)

    return matches


def _get_numerical_operation(question):
    """Identify the requested numerical operation."""

    normalized = question.lower()

    # Combined operation.
    asks_mean = any(
        term in normalized
        for term in ["average", "mean"]
    )
    asks_minimum = any(
        term in normalized
        for term in ["minimum", "minimum value", "lowest"]
    )
    asks_maximum = any(
        term in normalized
        for term in ["maximum", "maximum value", "highest"]
    )

    if asks_mean and asks_minimum and asks_maximum:
        return "all"

    operation_patterns = [
        (r"\b(average|mean)\b", "mean"),
        (r"\bmedian\b", "median"),
        (
            r"\b(standard deviation|std deviation|std)\b",
            "standard_deviation"
        ),
        (r"\b(minimum|min|lowest)\b", "minimum"),
        (r"\b(maximum|max|highest)\b", "maximum"),
        (r"\bsum\b", "sum")
    ]

    for pattern, operation in operation_patterns:
        if re.search(pattern, normalized):
            return operation

    return None


def _get_categorical_operation(question):
    """Identify the requested categorical operation."""

    normalized = question.lower()

    if any(
        phrase in normalized
        for phrase in [
            "most frequent",
            "most common",
            "common category",
            "mode"
        ]
    ):
        return "most_frequent"

    if any(
        phrase in normalized
        for phrase in [
            "percentage",
            "percentages",
            "proportion",
            "proportions",
            "share of"
        ]
    ):
        return "percentages"

    if any(
        phrase in normalized
        for phrase in [
            "unique count",
            "number of unique",
            "unique categories",
            "distinct categories",
            "how many categories"
        ]
    ):
        return "unique_count"

    if any(
        phrase in normalized
        for phrase in [
            "value counts",
            "category counts",
            "category frequencies",
            "frequency",
            "frequencies",
            "distribution of categories",
            "count of each"
        ]
    ):
        return "value_counts"

    return None


def _try_deterministic_analysis(df, question):
    """
    Route simple column-specific questions without relying on
    Gemini to guess the tool or column.
    """

    mentioned_columns = _find_exact_column_mentions(
        df,
        question
    )

    # Avoid guessing when multiple columns are mentioned.
    if len(mentioned_columns) != 1:
        return None

    column = mentioned_columns[0]

    column_roles = identify_column_roles(df)
    column_role = column_roles[column].get("suggested_role")

    tool_name = None
    parameters = {}

    if column_role == "Numerical":
        operation = _get_numerical_operation(question)

        if operation is None:
            return None

        tool_name = "numerical_analysis"
        parameters = {
            "column": column,
            "operation": operation
        }

    elif column_role == "Categorical":
        operation = _get_categorical_operation(question)

        if operation is None:
            return None

        tool_name = "categorical_analysis"
        parameters = {
            "column": column,
            "operation": operation
        }

    else:
        return None

    return {
        "tool_name": tool_name,
        "parameters": parameters
    }


def _build_system_instruction(df, rag_results):

    column_roles = identify_column_roles(df)

    schema_lines = [
        (
            f"- {col} "
            f"(Data type: {dtype}, "
            f"Suggested role: "
            f"{column_roles[col]['suggested_role']})"
        )
        for col, dtype in df.dtypes.items()
    ]

    schema_text = "\n".join(schema_lines)

    if rag_results:
        rag_sections = []

        for item in rag_results:
            metadata = json.dumps(
                item.get("metadata", {}),
                ensure_ascii=False,
                default=str
            )

            rag_sections.append(
                f"Document ID: {item.get('document_id', 'unknown')}\n"
                f"Metadata: {metadata}\n"
                f"Content:\n{item['document']}"
            )

        rag_text = "\n\n---\n\n".join(rag_sections)

    else:
        rag_text = "No RAG metadata retrieved."

    return (
        "You are an AI Data Science Copilot.\n"
        "Answer questions about the currently uploaded dataset.\n\n"

        "Rules:\n"
        "1. Always use exact column names from the schema.\n"
        "2. For calculations, statistics and correlations, always use the Python analysis tool.\n"
        "3. For average, minimum and maximum of the same numerical column, make ONE call using numerical_analysis with operation='all'.\n"
        "4. Do not make separate calls for mean, minimum and maximum when operation='all' can calculate them together.\n"
        "5. For other numerical operations, use numerical_analysis with the appropriate operation.\n"
        "6. Identify the column type and suggested role in the schema before selecting a tool.\n"
        "7. For categorical columns, NEVER use numerical_analysis.\n"
        "8. For the most common category or value, use categorical_analysis with operation='most_frequent'.\n"
        "9. For category frequencies or counts, use categorical_analysis with operation='value_counts'.\n"
        "10. For category percentages or proportions, use categorical_analysis with operation='percentages'.\n"
        "11. For the number of unique categories, use categorical_analysis with operation='unique_count'.\n"
        "12. For column information and missing values, use column_summary.\n"
        "13. For ALL date-related analysis, including date ranges, earliest/latest dates, "
        "month/year/weekday distributions, and busiest months or days, use datetime_analysis. "
        "Never use numerical_analysis for Date/Time columns. "
        "If the question asks about date distributions across the dataset, call "
        "datetime_analysis WITHOUT a column argument. "
        "If the question asks whether any date/time columns exist, also call "
        "datetime_analysis WITHOUT a column argument.\n"
        "14. For correlations, use correlation_analysis.\n"
        "15. For metadata and column descriptions, use retrieved metadata.\n"
        "16. Never invent dataset values or analysis results.\n"
        "17. Treat suggested target columns as unconfirmed.\n"
        "18. Base numerical and categorical answers on actual Python results.\n"
        "19. Explain results clearly and concisely.\n\n"

        f"Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
        f"Exact Columns, Data Types and Suggested Roles:\n{schema_text}\n\n"
        f"Retrieved Metadata Context:\n{rag_text}"
    )


def _build_analysis_function():

    analysis_function = types.FunctionDeclaration(
        name="run_analysis_tool",
        description=(
            "Execute one Python data analysis operation. "
            "Choose the tool based on the column's data type AND suggested role. "
            "Use numerical_analysis ONLY for numerical columns. "
            "Use categorical_analysis ONLY for categorical columns. "
            "For average use operation='mean'. "
            "For median use operation='median'. "
            "For standard deviation use operation='standard_deviation'. "
            "For minimum use operation='minimum'. "
            "For maximum use operation='maximum'. "
            "For sum use operation='sum'. "
            "For average, minimum and maximum together use operation='all'. "
            "For most common categories use operation='most_frequent'. "
            "For category frequencies use operation='value_counts'. "
            "For category percentages use operation='percentages'. "
            "For unique category count use operation='unique_count'. "
            "For discovering all date/time columns use datetime_analysis "
            "and omit column. "
            "For date distributions, month, year, weekday, date-range, "
            "earliest-date and latest-date questions, use datetime_analysis."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "tool_name": {
                    "type": "string",
                    "enum": [
                        "column_summary",
                        "numerical_analysis",
                        "categorical_analysis",
                        "datetime_analysis",
                        "correlation_analysis",
                        "statistical_analysis",
                        "automated_insights"
                    ]
                },
                "column": {
                    "type": "string",
                    "description": (
                        "Exact dataset column name. Omit this field for "
                        "dataset-wide datetime discovery and date distributions."
                    )
                },
                "operation": {
                    "type": "string",
                    "description": (
                        "Numerical operations: mean, median, minimum, maximum, "
                        "standard_deviation, sum, all. "
                        "Categorical operations: most_frequent, value_counts, "
                        "percentages, unique_count."
                    )
                }
            },
            "required": ["tool_name"]
        }
    )

    return types.Tool(
        function_declarations=[analysis_function]
    )


def _extract_tool_arguments(function_call):

    arguments = dict(function_call.args or {})
    tool_name = arguments.get("tool_name")

    if "parameters" in arguments:
        parameters = arguments["parameters"]

        if not isinstance(parameters, dict):
            raise ValueError("Invalid tool parameters.")

        while (
            isinstance(parameters, dict)
            and set(parameters) == {"parameters"}
            and isinstance(parameters["parameters"], dict)
        ):
            parameters = parameters["parameters"]

    else:
        parameters = {
            key: value
            for key, value in arguments.items()
            if key != "tool_name"
        }

    if not isinstance(parameters, dict):
        raise ValueError("Tool parameters must be a dictionary.")

    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("No valid analysis tool was selected.")

    return tool_name, parameters


def _get_response_text(response):

    if not response:
        return ""

    response_text = getattr(response, "text", None)

    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()

    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)

        for part in getattr(content, "parts", None) or []:
            part_text = getattr(part, "text", None)

            if isinstance(part_text, str) and part_text.strip():
                return part_text.strip()

    return ""


def _format_analysis_fallback(analysis_results):

    result_text = json.dumps(
        analysis_results,
        indent=2,
        ensure_ascii=False,
        default=str
    )

    return (
        "Python analysis completed successfully.\n\n"
        "Calculated results:\n\n"
        f"{result_text}"
    )


def _build_direct_analysis_response(
    df,
    question,
    tool_request
):
    """Execute a deterministic analysis request and format its response."""

    analysis_result = route_tool_request(
        df,
        tool_request
    )

    if not isinstance(analysis_result, dict):
        return {
            "success": False,
            "tool_called": True,
            "tool_request": tool_request,
            "error": "Analysis tool returned an invalid result."
        }

    if not analysis_result.get("success", False):
        return {
            "success": False,
            "tool_called": True,
            "tool_request": tool_request,
            "error": analysis_result.get(
                "error",
                "Analysis tool execution failed."
            )
        }

    return {
        "success": True,
        "tool_called": True,
        "retrieved_context": [],
        "retrieval_error": None,
        "tool_requests": [tool_request],
        "analysis_results": [analysis_result],
        "answer": _format_analysis_fallback([analysis_result]),
        "fallback_used": True
    }


def ask_dataset_question(
    df,
    question,
    dataset_id=None,
    top_k=5
):

    if not isinstance(question, str) or not question.strip():
        return {
            "success": False,
            "error": "Question must be a non-empty string."
        }

    question = question.strip()

    # STEP 1: DATASET-WIDE DATETIME DISCOVERY.
    if _is_datetime_discovery_question(question):

        tool_request = {
            "tool_name": "datetime_analysis",
            "parameters": {}
        }

        print("\n========== DIRECT DATETIME ROUTING ==========")
        print("QUESTION:", question)
        print("DIRECT TOOL REQUEST:", tool_request)

        result = _build_direct_analysis_response(
            df,
            question,
            tool_request
        )

        print("DIRECT DATETIME RESULT:", result)
        print("========== END DIRECT DATETIME ROUTING ==========\n")

        return result

    # STEP 2: DETERMINISTIC COLUMN-SPECIFIC ANALYSIS.
    # This avoids incorrect Gemini tool/column selection for
    # straightforward numerical and categorical questions.
    direct_tool_request = _try_deterministic_analysis(
        df,
        question
    )

    if direct_tool_request is not None:

        print("\n========== DIRECT ANALYSIS ROUTING ==========")
        print("QUESTION:", question)
        print("DIRECT TOOL REQUEST:", direct_tool_request)

        result = _build_direct_analysis_response(
            df,
            question,
            direct_tool_request
        )

        print("DIRECT ANALYSIS RESULT:", result)
        print("========== END DIRECT ANALYSIS ROUTING ==========\n")

        return result

    # STEP 3: RETRIEVE RAG DOCUMENTS.
    rag_results = []
    retrieval_error = None

    if dataset_id:
        try:
            retrieval = retrieve_relevant_documents(
                question=question,
                dataset_id=dataset_id,
                top_k=top_k
            )

            rag_results = retrieval.get("results", [])

            if not retrieval.get("success", False):
                retrieval_error = retrieval.get(
                    "error",
                    "RAG retrieval is unavailable."
                )

        except Exception as error:
            retrieval_error = (
                f"{type(error).__name__}: {error}"
            )

    # STEP 4: BUILD GEMINI CONFIGURATION.
    system_instruction = _build_system_instruction(
        df,
        rag_results
    )

    analysis_tool = _build_analysis_function()

    user_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=question)]
    )

    client = get_gemini_client()

    try:
        requires_analysis = _requires_analysis_tool(question)

        config_options = {
            "system_instruction": system_instruction,
            "tools": [analysis_tool],
            "temperature": 0
        }

        if requires_analysis:
            config_options["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY"
                )
            )

        # STEP 5: FIRST GEMINI CALL.
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[user_content],
            config=types.GenerateContentConfig(**config_options)
        )

        function_calls = response.function_calls or []

        if not function_calls:

            if requires_analysis:
                return {
                    "success": False,
                    "tool_called": False,
                    "error": (
                        "Gemini did not execute the required "
                        "Python analysis tool."
                    ),
                    "retrieved_context": rag_results,
                    "retrieval_error": retrieval_error
                }

            answer = _get_response_text(response)

            return {
                "success": True,
                "tool_called": False,
                "answer": answer or "No response generated.",
                "retrieved_context": rag_results,
                "retrieval_error": retrieval_error
            }

        # STEP 6: EXECUTE GEMINI FUNCTION CALLS.
        analysis_results = []
        function_response_parts = []
        tool_requests = []

        for function_call in function_calls:

            if function_call.name != "run_analysis_tool":
                return {
                    "success": False,
                    "error": "Unexpected function selected."
                }

            try:
                tool_name, parameters = _extract_tool_arguments(
                    function_call
                )

            except ValueError as error:
                return {
                    "success": False,
                    "tool_called": True,
                    "error": str(error)
                }

            tool_request = {
                "tool_name": tool_name,
                "parameters": parameters
            }

            tool_requests.append(tool_request)

            analysis_result = route_tool_request(
                df,
                tool_request
            )

            if not isinstance(analysis_result, dict):
                return {
                    "success": False,
                    "tool_called": True,
                    "tool_request": tool_request,
                    "error": "Analysis tool returned an invalid result."
                }

            if not analysis_result.get("success", False):
                return {
                    "success": False,
                    "tool_called": True,
                    "tool_request": tool_request,
                    "error": analysis_result.get(
                        "error",
                        "Analysis tool execution failed."
                    )
                }

            analysis_results.append(analysis_result)

            safe_result = json.loads(
                json.dumps(
                    analysis_result,
                    default=str
                )
            )

            function_response_parts.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": safe_result}
                )
            )

        # STEP 7: SEND FUNCTION RESULTS TO GEMINI.
        if (
            not response.candidates
            or not response.candidates[0].content
        ):
            return {
                "success": True,
                "tool_called": True,
                "tool_requests": tool_requests,
                "analysis_results": analysis_results,
                "answer": _format_analysis_fallback(
                    analysis_results
                ),
                "fallback_used": True
            }

        model_function_content = (
            response.candidates[0].content
        )

        function_response_content = types.Content(
            role="user",
            parts=function_response_parts
        )

        # STEP 8: FINAL GEMINI RESPONSE.
        final_response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                user_content,
                model_function_content,
                function_response_content
            ],
            config=types.GenerateContentConfig(
                system_instruction=(
                    system_instruction
                    + "\n\nPython analysis has already been executed. "
                    "Use the returned results to answer the original "
                    "question. Do not call another tool or invent values."
                ),
                temperature=0
            )
        )

        final_answer = _get_response_text(final_response)
        fallback_used = False

        if not final_answer:
            print(
                "WARNING: Gemini returned an empty final response."
            )

            final_answer = _format_analysis_fallback(
                analysis_results
            )

            fallback_used = True

        return {
            "success": True,
            "tool_called": True,
            "retrieved_context": rag_results,
            "retrieval_error": retrieval_error,
            "tool_requests": tool_requests,
            "analysis_results": analysis_results,
            "answer": final_answer,
            "fallback_used": fallback_used
        }

    finally:
        client.close()
