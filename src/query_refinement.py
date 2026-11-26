"""
Query Refinement Layer for AI Data Analyst.

Uses the actual SQLite schema to:
- understand natural-language questions
- map fuzzy terms to real columns
- handle multiple conditions and cross-questions
- prevent hallucinated columns
- generate a read-only SQL query
- create a refined prompt for PandasAI
"""

import json
from typing import Dict, Any, Optional

from src.llm_engine import execute_groq_prompt
from src.database import (
    format_schema_for_prompt,
    get_table_schema,
    DEFAULT_TABLE_NAME,
)


REFINEMENT_SYSTEM_PROMPT = """
You are an expert data analyst and query refinement engine.

Your job is to understand a user's natural-language question
using ONLY the supplied database schema.

IMPORTANT RULES:

1. NEVER invent a column, table, metric, category, or value
   that does not exist in the schema.

2. Use the exact column names provided in the schema.

3. You may map natural-language terms to existing columns.
   Example:
   "price" can map to a column named "Price"
   if that column actually exists.

4. Support complex questions involving:
   - multiple filters
   - AND / OR conditions
   - comparisons
   - grouping
   - aggregation
   - sorting
   - ranking
   - averages
   - minimum / maximum
   - counts
   - percentages
   - relationships between columns
   - multi-step analytical questions

5. Questions may contain multiple parts.
   Understand the complete question before generating the query.

6. Generate ONLY a read-only SQLite SELECT query.

7. Never generate:
   INSERT
   UPDATE
   DELETE
   DROP
   ALTER
   CREATE
   or other database-modifying statements.

8. If the requested information cannot be determined
   from the available columns, set is_answerable to false.

9. If the question is ambiguous but can reasonably be interpreted
   using the available schema, explain the interpretation.

10. Return ONLY valid JSON.
"""


def refine_user_query(
    user_query: str,
    table_name: str = DEFAULT_TABLE_NAME,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Refine a natural-language question using the current
    SQLite database schema.
    """

    schema_info = get_table_schema(table_name)

    if not schema_info.get("exists", False):

        return {
            "is_answerable": False,
            "raw_query": user_query,
            "refined_question": "",
            "mapped_columns": [],
            "operations": [],
            "generated_sql": "",
            "explanation": (
                "No active dataset is loaded. "
                "Please load a CSV dataset first."
            ),
            "refinement_summary": "Dataset is unavailable.",
        }

    schema_text = format_schema_for_prompt(schema_info)

    prompt = f"""
DATABASE SCHEMA
---------------
{schema_text}

TABLE
-----
{schema_info["table_name"]}

USER QUESTION
-------------
{user_query}

Analyze the user's complete question.

Return ONLY this JSON structure:

{{
    "is_answerable": true,
    "explanation": "Explain how the question was interpreted.",
    "refinement_summary": "One concise sentence describing the analysis.",
    "refined_question": "A precise natural-language instruction for PandasAI.",
    "mapped_columns": [
        "exact_column_name"
    ],
    "operations": [
        "FILTER",
        "GROUP_BY",
        "AGGREGATE",
        "SORT"
    ],
    "generated_sql": "SELECT ... FROM {schema_info["table_name"]} ..."
}}

If the question cannot be answered from the schema:

{{
    "is_answerable": false,
    "explanation": "Explain which required information is missing.",
    "refinement_summary": "Question cannot be answered from the dataset.",
    "refined_question": "",
    "mapped_columns": [],
    "operations": [],
    "generated_sql": ""
}}

Remember:

- Use only real columns.
- Use the exact table name.
- SQL must be read-only.
- Handle multiple conditions correctly.
- Do not invent data.
"""

    try:

        raw_response = execute_groq_prompt(
            prompt=prompt,
            system_prompt=REFINEMENT_SYSTEM_PROMPT,
            model=model,
            api_key=api_key,
            temperature=0.0,
            json_mode=True,
        )

        result = json.loads(raw_response)

        # Always preserve the original question.
        result["raw_query"] = user_query

        # Make sure required fields exist.
        result.setdefault("mapped_columns", [])
        result.setdefault("operations", [])
        result.setdefault("generated_sql", "")
        result.setdefault("refined_question", "")
        result.setdefault("explanation", "")
        result.setdefault("refinement_summary", "")

        # -----------------------------------------------------
        # Safety check: generated SQL must be read-only
        # -----------------------------------------------------

        sql = str(
            result.get("generated_sql", "")
        ).strip()

        sql_lower = sql.lower()

        forbidden = [
            "insert ",
            "update ",
            "delete ",
            "drop ",
            "alter ",
            "create ",
            "replace ",
            "truncate ",
        ]

        if any(word in sql_lower for word in forbidden):
            result["is_answerable"] = False
            result["generated_sql"] = ""
            result["explanation"] = (
                "The generated query was rejected because "
                "it was not a read-only query."
            )

        elif sql and not (
            sql_lower.startswith("select")
            or sql_lower.startswith("with")
        ):
            result["is_answerable"] = False
            result["generated_sql"] = ""
            result["explanation"] = (
                "The generated query was rejected because "
                "it was not a valid read-only SELECT query."
            )

        return result

    except json.JSONDecodeError as e:

        return {
            "is_answerable": False,
            "raw_query": user_query,
            "refined_question": "",
            "mapped_columns": [],
            "operations": [],
            "generated_sql": "",
            "explanation": (
                "The query refinement model did not return "
                "valid structured JSON."
            ),
            "refinement_summary": "Query refinement failed.",
            "error": str(e),
        }

    except Exception as e:

        # IMPORTANT:
        # Never pretend the question is answerable if
        # the refinement layer failed.

        return {
            "is_answerable": False,
            "raw_query": user_query,
            "refined_question": "",
            "mapped_columns": [],
            "operations": [],
            "generated_sql": "",
            "explanation": (
                "The query could not be refined because "
                "the refinement service returned an error."
            ),
            "refinement_summary": "Query refinement failed.",
            "error": str(e),
        }