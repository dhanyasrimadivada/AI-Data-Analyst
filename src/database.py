"""
SQLite Database Layer for AI Data Analyst.
Provides dynamic CSV-to-SQLite synchronization, schema introspection,
and SQL query execution with performance metrics.
"""

import re
import time
import sqlite3
import pandas as pd
from typing import Dict, Any, List, Optional
from pathlib import Path
from src.config import SQLITE_DB_PATH

DEFAULT_TABLE_NAME = "uploaded_dataset"


def sanitize_identifier(name: str) -> str:
    """Sanitize column or table names to be valid SQLite identifiers."""
    clean = re.sub(r"[^\w\s]", "_", str(name).strip())
    clean = re.sub(r"\s+", "_", clean)
    if clean and clean[0].isdigit():
        clean = f"col_{clean}"
    return clean or "column"


def get_db_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Create and return a connection to the SQLite database."""
    target_path = db_path or SQLITE_DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    return conn


def sync_dataframe_to_sqlite(
    df: pd.DataFrame,
    table_name: str = DEFAULT_TABLE_NAME,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Dynamically sync a pandas DataFrame into SQLite.
    Sanitizes column names and stores metadata.
    """
    clean_df = df.copy()
    
    # Rename columns to SQLite safe identifiers
    column_mapping = {col: sanitize_identifier(col) for col in clean_df.columns}
    clean_df.rename(columns=column_mapping, inplace=True)
    
    # Convert datetime objects to string format for SQLite compatibility
    for col in clean_df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        clean_df[col] = clean_df[col].astype(str)

    sanitized_table = sanitize_identifier(table_name)
    conn = get_db_connection(db_path)
    
    start_time = time.perf_counter()
    try:
        clean_df.to_sql(sanitized_table, conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()
        
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    
    return {
        "table_name": sanitized_table,
        "row_count": len(clean_df),
        "column_count": len(clean_df.columns),
        "columns": list(clean_df.columns),
        "original_columns": list(df.columns),
        "column_mapping": column_mapping,
        "sync_duration_ms": duration_ms,
        "db_path": str(db_path or SQLITE_DB_PATH),
    }


def execute_sql(
    query: str,
    params: Optional[List[Any]] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute a read-only SQL query against SQLite.

    Only SELECT, WITH and EXPLAIN queries are permitted.
    """

    clean_query = query.strip().rstrip(";")
    start_time = time.perf_counter()

    query_lower = clean_query.lower()

    # ---------------------------------------------------------
    # Read-only protection
    # ---------------------------------------------------------

    if not (
        query_lower.startswith("select")
        or query_lower.startswith("with")
        or query_lower.startswith("explain")
    ):
        return {
            "success": False,
            "data": pd.DataFrame(),
            "row_count": 0,
            "duration_ms": 0,
            "query": clean_query,
            "error": (
                "Only read-only SELECT, WITH, "
                "or EXPLAIN queries are allowed."
            ),
        }

    conn = get_db_connection(db_path)

    try:

        result_df = pd.read_sql_query(
            clean_query,
            conn,
            params=params,
        )

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        return {
            "success": True,
            "data": result_df,
            "row_count": len(result_df),
            "duration_ms": duration_ms,
            "query": clean_query,
            "error": None,
        }

    except Exception as e:

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        return {
            "success": False,
            "data": pd.DataFrame(),
            "row_count": 0,
            "duration_ms": duration_ms,
            "query": clean_query,
            "error": str(e),
        }

    finally:

        conn.close()


def get_table_schema(
    table_name: str = DEFAULT_TABLE_NAME,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Inspect the schema and statistical summary of a table in SQLite.
    Returns rich metadata for grounding the LLM prompt.
    """
    sanitized_table = sanitize_identifier(table_name)
    conn = get_db_connection(db_path)
    
    try:
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({sanitized_table})")
        columns_info = cursor.fetchall()
        
        if not columns_info:
            return {"exists": False, "table_name": sanitized_table, "columns": []}
            
        sample_df = pd.read_sql_query(f"SELECT * FROM {sanitized_table} LIMIT 3", conn)
        cursor.execute(f"SELECT COUNT(*) FROM {sanitized_table}")
        total_rows = cursor.fetchone()[0]
        
        columns_meta = []
        for col in columns_info:
            col_name = col["name"]
            col_type = col["type"]
            samples = sample_df[col_name].dropna().tolist() if col_name in sample_df.columns else []
            sample_str = ", ".join(map(str, samples[:3])) if samples else "N/A"
            
            columns_meta.append({
                "name": col_name,
                "type": col_type,
                "nullable": not bool(col["notnull"]),
                "sample_values": sample_str,
            })
            
        return {
            "exists": True,
            "table_name": sanitized_table,
            "total_rows": total_rows,
            "columns": columns_meta,
            "sample_records": sample_df.to_dict(orient="records"),
        }
    except Exception as e:
        return {"exists": False, "table_name": sanitized_table, "error": str(e), "columns": []}
    finally:
        conn.close()


def format_schema_for_prompt(schema_info: Dict[str, Any]) -> str:
    """Format schema dictionary into a concise markdown text for LLM prompts."""
    if not schema_info.get("exists", False):
        return "No active SQLite table found."
        
    lines = [
        f"Database Table: `{schema_info['table_name']}` (Total Rows: {schema_info['total_rows']})",
        "Columns & Inferred Types:",
    ]
    for col in schema_info["columns"]:
        lines.append(f"- `{col['name']}` ({col['type']}): Samples: [{col['sample_values']}]")
        
    return "\n".join(lines)