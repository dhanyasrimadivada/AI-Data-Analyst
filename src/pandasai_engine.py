"""
PandasAI Engine for AI Data Analyst.

Uses PandasAI with a direct Groq LLM connection.
No LiteLLM is used.
"""

import time
from typing import Dict, Any, Optional

import pandas as pd
import pandasai as pai

from src.llm_engine import GroqLLM
from src.config import GROQ_API_KEY, DEFAULT_GROQ_MODEL


def run_pandasai_query(
    df: pd.DataFrame,
    query: str,
    table_name: str = "dataset",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:

    effective_key = api_key or GROQ_API_KEY

    if not effective_key:
        return {
            "success": False,
            "result_type": "error",
            "result_value": "Groq API key is missing.",
            "code_executed": "",
            "duration_ms": 0,
            "error": "Missing GROQ_API_KEY",
        }

    start_time = time.perf_counter()

    try:
        # ---------------------------------------------------------
        # 1. Create the direct Groq LLM
        # ---------------------------------------------------------

        llm = GroqLLM(
            api_key=effective_key,
            model=model or DEFAULT_GROQ_MODEL,
            temperature=0.0,
        )

        # ---------------------------------------------------------
        # 2. Convert normal Pandas DataFrame to PandasAI DataFrame
        # ---------------------------------------------------------

        pandasai_df = pai.DataFrame(df)

        # ---------------------------------------------------------
        # 3. Create PandasAI Agent with our Groq LLM
        # ---------------------------------------------------------

        agent = pai.Agent(
            pandasai_df,
            config={
                "llm": llm,
                "verbose": True,
                "enable_cache": False,
            },
        )

        # ---------------------------------------------------------
        # 4. Ask PandasAI the user's natural-language question
        # ---------------------------------------------------------

        response = agent.chat(query)

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        # ---------------------------------------------------------
        # 5. Extract response value
        # ---------------------------------------------------------

        result_value = response

        if hasattr(response, "value"):
            result_value = response.value

        # ---------------------------------------------------------
        # 6. Try to capture generated code/query
        # ---------------------------------------------------------

        code_executed = ""

        # PandasAI response/session objects can expose
        # generated code differently depending on the operation.
        for obj in [response, agent, pandasai_df]:

            for attribute in [
                "last_code_executed",
                "code_executed",
                "last_code",
                "generated_code",
            ]:

                value = getattr(obj, attribute, None)

                if value:
                    code_executed = str(value)
                    break

            if code_executed:
                break

        # ---------------------------------------------------------
        # 7. Determine result type
        # ---------------------------------------------------------

        if isinstance(result_value, pd.DataFrame):
            result_type = "dataframe"

        elif isinstance(result_value, (int, float)):
            result_type = "number"

        elif isinstance(result_value, str):
            result_type = "string"

        else:
            result_type = "other"

        return {
            "success": True,
            "result_type": result_type,
            "result_value": result_value,
            "code_executed": code_executed,
            "duration_ms": duration_ms,
            "error": None,
        }

    except Exception as e:

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2
        )

        return {
            "success": False,
            "result_type": "error",
            "result_value": str(e),
            "code_executed": "",
            "duration_ms": duration_ms,
            "error": str(e),
        }