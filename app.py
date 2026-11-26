import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    GROQ_API_KEY,
    DEFAULT_GROQ_MODEL,
    AVAILABLE_MODELS,
)

from src.database import (
    DEFAULT_TABLE_NAME,
    sync_dataframe_to_sqlite,
    execute_sql,
)

from src.query_refinement import refine_user_query

from src.pandasai_engine import run_pandasai_query

from src.visualizations import (
    analyze_dataframe_types,
    render_distribution_chart,
    render_categorical_breakdown,
    render_correlation_or_relationship,
    render_trend_or_group_comparison,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
)


# =========================================================
# SESSION STATE
# =========================================================

if "current_df" not in st.session_state:
    st.session_state.current_df = None

if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

if "dataset_path" not in st.session_state:
    st.session_state.dataset_path = None

if "file_signature" not in st.session_state:
    st.session_state.file_signature = None

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_refinement" not in st.session_state:
    st.session_state.last_refinement = None


# =========================================================
# FILE SIGNATURE
# =========================================================

def get_file_signature(path):
    """Return a signature that changes when the file changes."""

    file_path = Path(path)

    if not file_path.exists():
        return None

    stat = file_path.stat()

    return (
        stat.st_mtime_ns,
        stat.st_size,
    )


# =========================================================
# LOAD CSV
# =========================================================

def load_csv(path):
    """Safely load a CSV file."""

    try:
        df = pd.read_csv(path)

        if df.empty:
            st.error("The CSV file is empty.")
            return None

        return df

    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        return None


# =========================================================
# PROCESS DATASET
# =========================================================

def process_dataset(
    df,
    dataset_name,
    dataset_path=None,
):
    """
    Store the DataFrame in session state
    and synchronize it with SQLite.
    """

    st.session_state.current_df = df.copy()

    st.session_state.dataset_name = dataset_name

    st.session_state.dataset_path = dataset_path

    sync_dataframe_to_sqlite(
        df,
        table_name=DEFAULT_TABLE_NAME,
    )


# =========================================================
# HEADER
# =========================================================

st.title("📊 AI Data Analyst")

st.caption(
    "Dynamic CSV analysis powered by PandasAI, Groq and SQLite."
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("⚙️ Data Source")

    source_type = st.radio(
        "Choose data source",
        [
            "Upload CSV",
            "Live CSV",
        ],
    )

    st.divider()

    st.header("🤖 AI Model")

    model = st.selectbox(
        "Groq Model",
        AVAILABLE_MODELS,
        index=(
            AVAILABLE_MODELS.index(DEFAULT_GROQ_MODEL)
            if DEFAULT_GROQ_MODEL in AVAILABLE_MODELS
            else 0
        ),
    )


# =========================================================
# UPLOAD CSV
# =========================================================

if source_type == "Upload CSV":

    st.subheader("📁 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.error("The uploaded CSV is empty.")

            else:

                process_dataset(
                    df=df,
                    dataset_name=uploaded_file.name,
                )

                st.session_state.file_signature = None

                st.success(
                    f"Loaded {uploaded_file.name} "
                    f"({len(df):,} rows)"
                )

        except Exception as e:

            st.error(
                f"Unable to process CSV: {e}"
            )


# =========================================================
# LIVE CSV
# =========================================================

else:

    st.subheader("🔄 Live Data")

    live_csv_path = (
        Path(__file__).resolve().parent
        / "data"
        / "live_data.csv"
    )

    if not live_csv_path.exists():

        st.warning(
            "Live data source is not available yet."
        )

        st.info(
            "Make sure data/live_data.csv exists."
        )

    else:

        # -------------------------------------------------
        # REFRESH BUTTON
        # -------------------------------------------------

        if st.button(
            "🔄 Refresh Live Data",
            key="refresh_live_data",
        ):

            latest_df = load_csv(
                live_csv_path
            )

            if latest_df is not None:

                process_dataset(
                    df=latest_df,
                    dataset_name=live_csv_path.name,
                    dataset_path=str(live_csv_path),
                )

                st.session_state.file_signature = (
                    get_file_signature(
                        live_csv_path
                    )
                )

                # Clear previous AI result because
                # the underlying data has changed.
                st.session_state.last_result = None

                st.session_state.last_refinement = None

                st.success(
                    f"Live data refreshed successfully — "
                    f"{len(latest_df):,} rows loaded."
                )

        # -------------------------------------------------
        # INITIAL LOAD
        # -------------------------------------------------

        current_signature = get_file_signature(
            live_csv_path
        )

        needs_initial_load = (
            st.session_state.current_df is None
            or st.session_state.dataset_path
            != str(live_csv_path)
        )

        if needs_initial_load:

            latest_df = load_csv(
                live_csv_path
            )

            if latest_df is not None:

                process_dataset(
                    df=latest_df,
                    dataset_name=live_csv_path.name,
                    dataset_path=str(live_csv_path),
                )

                st.session_state.file_signature = (
                    current_signature
                )

        # -------------------------------------------------
        # LIVE STATUS
        # -------------------------------------------------

        st.success(
            "🟢 Connected to live data source"
        )

        current_rows = len(
            st.session_state.current_df
        )

        st.caption(
            f"Current records: {current_rows:,}"
        )

        st.caption(
            "Click 'Refresh Live Data' after new rows "
            "are added to the CSV."
        )


# =========================================================
# CHECK DATASET
# =========================================================

df = st.session_state.current_df


if df is None:

    st.info(
        "Upload a CSV or select Live CSV "
        "to start analysis."
    )

    st.stop()


# =========================================================
# DATASET TYPE ANALYSIS
# =========================================================

types = analyze_dataframe_types(df)


# =========================================================
# DASHBOARD
# =========================================================

st.divider()

st.subheader("📈 Dataset Dashboard")


# =========================================================
# VISUAL 1 — DISTRIBUTION
# =========================================================

if types["numeric"]:

    numeric_column = st.selectbox(
        "Choose numeric field",
        types["numeric"],
        key="distribution_column",
    )

    fig1 = render_distribution_chart(
        df,
        numeric_column,
    )

    st.plotly_chart(
        fig1,
        use_container_width=True,
    )


# =========================================================
# VISUAL 2 — CATEGORY BREAKDOWN
# =========================================================

if types["categorical"]:

    category_column = st.selectbox(
        "Choose category",
        types["categorical"],
        key="category_column",
    )

    fig2 = render_categorical_breakdown(
        df,
        category_column,
    )

    st.plotly_chart(
        fig2,
        use_container_width=True,
    )


# =========================================================
# VISUAL 3 — CORRELATION / RELATIONSHIP
# =========================================================

fig3 = render_correlation_or_relationship(
    df
)

st.plotly_chart(
    fig3,
    use_container_width=True,
)


# =========================================================
# VISUAL 4 — TREND / GROUP COMPARISON
# =========================================================

fig4 = render_trend_or_group_comparison(
    df
)

st.plotly_chart(
    fig4,
    use_container_width=True,
)


# =========================================================
# ASK YOUR DATA
# =========================================================

st.divider()

st.subheader("💬 Ask Your Data")

question = st.text_area(
    "Enter your question",
    placeholder=(
        "Example: Which product generated the highest revenue?"
    ),
    height=120,
)


# =========================================================
# ANALYZE BUTTON
# =========================================================

if st.button(
    "🔍 Analyze",
    type="primary",
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()


    if not GROQ_API_KEY:

        st.error(
            "Groq API key is not configured."
        )

        st.stop()


    with st.spinner(
        "Understanding your question..."
    ):

        # -------------------------------------------------
        # QUERY REFINEMENT
        # -------------------------------------------------

        refinement = refine_user_query(
            question,
            table_name=DEFAULT_TABLE_NAME,
            model=model,
            api_key=GROQ_API_KEY,
        )

        st.session_state.last_refinement = (
            refinement
        )


        # -------------------------------------------------
        # ANSWERABILITY CHECK
        # -------------------------------------------------

        if not refinement.get(
            "is_answerable",
            False,
        ):

            st.error(
                refinement.get(
                    "explanation",
                    "The question cannot be answered "
                    "using the current dataset.",
                )
            )

            st.stop()


        refined_question = refinement.get(
            "refined_question",
            question,
        )


        # -------------------------------------------------
        # PANDASAI ANALYSIS
        # -------------------------------------------------

        pandasai_result = run_pandasai_query(
            df=df,
            query=refined_question,
            table_name=DEFAULT_TABLE_NAME,
            model=model,
            api_key=GROQ_API_KEY,
        )

        st.session_state.last_result = (
            pandasai_result
        )


        # -------------------------------------------------
        # ERROR HANDLING
        # -------------------------------------------------

        if not pandasai_result.get(
            "success",
            False,
        ):

            st.error(
                pandasai_result.get(
                    "error",
                    "PandasAI analysis failed.",
                )
            )

            st.stop()


# =========================================================
# ANALYSIS RESULT
# =========================================================

result = st.session_state.last_result


if result:

    st.divider()

    st.subheader(
        "💡 Analysis Result"
    )

    result_type = result.get(
        "result_type"
    )

    result_value = result.get(
        "result_value"
    )


    # -----------------------------------------------------
    # STRING
    # -----------------------------------------------------

    if result_type == "string":

        st.write(
            result_value
        )


    # -----------------------------------------------------
    # NUMBER
    # -----------------------------------------------------

    elif result_type == "number":

        st.metric(
            "Result",
            result_value,
        )


    # -----------------------------------------------------
    # DATAFRAME
    # -----------------------------------------------------

    elif result_type == "dataframe":

        st.dataframe(
            result_value,
            use_container_width=True,
        )


    # -----------------------------------------------------
    # PLOT
    # -----------------------------------------------------

    elif result_type == "plot":

        if (
            isinstance(
                result_value,
                str,
            )
            and os.path.exists(
                result_value
            )
        ):

            st.image(
                result_value
            )

        else:

            st.write(
                result_value
            )


    # -----------------------------------------------------
    # FALLBACK
    # -----------------------------------------------------

    else:

        st.write(
            result_value
        )


# =========================================================
# PANDASAI QUERY CAPTURE
# =========================================================

if result:

    with st.expander(
        "🔎 PandasAI Query Capture"
    ):

        refinement = (
            st.session_state.last_refinement
        )


        if refinement:

            st.markdown(
                "### Original Question"
            )

            st.write(
                refinement.get(
                    "raw_query",
                    "",
                )
            )


            st.markdown(
                "### Refined Question"
            )

            st.write(
                refinement.get(
                    "refined_question",
                    "",
                )
            )


            st.markdown(
                "### Mapped Columns"
            )

            st.write(
                refinement.get(
                    "mapped_columns",
                    [],
                )
            )


            st.markdown(
                "### Operations"
            )

            st.write(
                refinement.get(
                    "operations",
                    [],
                )
            )


            generated_sql = (
                refinement.get(
                    "generated_sql",
                    "",
                )
            )


            if generated_sql:

                st.markdown(
                    "### Generated SQL"
                )

                st.code(
                    generated_sql,
                    language="sql",
                )


        st.markdown(
            "### PandasAI Generated Python"
        )


        generated_code = result.get(
            "code_executed",
            "",
        )


        if generated_code:

            st.code(
                generated_code,
                language="python",
            )

        else:

            st.info(
                "PandasAI code capture unavailable."
            )


        st.caption(
            f"Execution time: "
            f"{result.get('duration_ms', 0)} ms"
        )


# =========================================================
# SQL INSPECTOR
# =========================================================

with st.expander(
    "🗄️ SQL Inspector"
):

    st.caption(
        "Only read-only SELECT, WITH and EXPLAIN "
        "queries are allowed."
    )


    sql_input = st.text_area(
        "SQL Query",
        placeholder=(
            "SELECT * FROM uploaded_dataset LIMIT 10"
        ),
        height=120,
    )


    if st.button(
        "▶ Run SQL",
        key="run_sql",
    ):

        if not sql_input.strip():

            st.warning(
                "Enter a SQL query."
            )

        else:

            sql_lower = (
                sql_input
                .strip()
                .lower()
            )


            is_read_only = (
                sql_lower.startswith("select")
                or sql_lower.startswith("with")
                or sql_lower.startswith("explain")
            )


            if not is_read_only:

                st.error(
                    "Only read-only SELECT, WITH "
                    "and EXPLAIN queries are permitted."
                )

            else:

                sql_result = execute_sql(
                    sql_input
                )


                if sql_result["success"]:

                    st.dataframe(
                        sql_result["data"],
                        use_container_width=True,
                    )

                    st.caption(
                        f"SQL execution time: "
                        f"{sql_result['duration_ms']} ms"
                    )

                else:

                    st.error(
                        sql_result["error"]
                    )