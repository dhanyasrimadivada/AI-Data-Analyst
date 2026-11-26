"""
Dynamic Visualizations Module for AI Data Analyst.

Generates dataset-agnostic Plotly visualizations
for uploaded and live CSV datasets.
"""

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# =========================================================
# COMMON CHART SETTINGS
# =========================================================

CHART_HEIGHT = 420

COMMON_LAYOUT = dict(
    template="plotly_white",
    height=CHART_HEIGHT,
    margin=dict(
        l=50,
        r=35,
        t=70,
        b=50,
    ),
)


# =========================================================
# DATA TYPE ANALYSIS
# =========================================================

def analyze_dataframe_types(
    df: pd.DataFrame,
) -> Dict[str, List[str]]:
    """
    Classify columns into:
    numeric, categorical, datetime and identifiers.
    """

    numeric_cols = (
        df.select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    datetime_cols = []

    # -----------------------------------------------------
    # Detect datetime columns
    # -----------------------------------------------------

    for col in df.columns:

        if col in numeric_cols:
            continue

        if pd.api.types.is_datetime64_any_dtype(
            df[col]
        ):
            datetime_cols.append(col)
            continue

        if df[col].dtype == "object":

            sample = (
                df[col]
                .dropna()
                .head(10)
            )

            if not sample.empty:

                try:

                    with warnings.catch_warnings():

                        warnings.simplefilter(
                            "ignore"
                        )

                        pd.to_datetime(
                            sample,
                            errors="raise",
                            format="mixed",
                        )

                    datetime_cols.append(col)

                except Exception:
                    pass

    # -----------------------------------------------------
    # Detect categorical / identifier columns
    # -----------------------------------------------------

    categorical_cols = []
    identifier_cols = []

    for col in df.columns:

        if (
            col in numeric_cols
            or col in datetime_cols
        ):
            continue

        non_null = df[col].dropna()

        if non_null.empty:

            categorical_cols.append(col)

            continue

        unique_count = non_null.nunique()
        total_count = len(non_null)

        unique_ratio = (
            unique_count / total_count
        )

        # Likely ID / identifier
        if (
            unique_ratio > 0.8
            and total_count > 20
        ):

            identifier_cols.append(col)

        else:

            categorical_cols.append(col)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "identifiers": identifier_cols,
    }


# =========================================================
# CHART 1 — DISTRIBUTION
# =========================================================

def render_distribution_chart(
    df: pd.DataFrame,
    selected_col: Optional[str] = None,
) -> go.Figure:
    """
    Distribution chart with histogram,
    boxplot, mean and median.
    """

    types = analyze_dataframe_types(df)

    numeric_cols = types["numeric"]

    if not numeric_cols:

        fig = go.Figure()

        fig.add_annotation(
            text="No numeric columns available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=16),
        )

        fig.update_layout(
            title="📈 Distribution Analysis",
            **COMMON_LAYOUT,
        )

        return fig

    col = (
        selected_col
        if selected_col in numeric_cols
        else numeric_cols[0]
    )

    series = (
        pd.to_numeric(
            df[col],
            errors="coerce",
        )
        .dropna()
    )

    if series.empty:

        fig = go.Figure()

        fig.update_layout(
            title=f"📈 Distribution of {col}",
            **COMMON_LAYOUT,
        )

        return fig

    mean_value = series.mean()
    median_value = series.median()

    fig = px.histogram(
        df,
        x=col,
        nbins=30,
        marginal="box",
        title=(
            f"📈 Distribution of <b>{col}</b>"
        ),
        labels={
            col: col,
            "count": "Frequency",
        },
        opacity=0.85,
    )

    fig.add_vline(
        x=mean_value,
        line_dash="dash",
        annotation_text=(
            f"Mean: {mean_value:,.2f}"
        ),
        annotation_position="top left",
    )

    fig.add_vline(
        x=median_value,
        line_dash="dot",
        annotation_text=(
            f"Median: {median_value:,.2f}"
        ),
        annotation_position="top right",
    )

    fig.update_traces(
        hovertemplate=(
            f"<b>{col}</b>: "
            "%{x:,.2f}"
            "<br>Frequency: %{y}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        **COMMON_LAYOUT,
        bargap=0.08,
        xaxis_title=col,
        yaxis_title="Frequency",
    )

    return fig


# =========================================================
# CHART 2 — CATEGORICAL BREAKDOWN
# =========================================================

def render_categorical_breakdown(
    df: pd.DataFrame,
    selected_col: Optional[str] = None,
) -> go.Figure:
    """
    Horizontal bar chart showing the
    most common categories.
    """

    types = analyze_dataframe_types(df)

    categorical_cols = types["categorical"]

    if not categorical_cols:

        categorical_cols = (
            types["identifiers"]
            or []
        )

    if not categorical_cols:

        fig = go.Figure()

        fig.add_annotation(
            text="No categorical columns available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=16),
        )

        fig.update_layout(
            title="📊 Category Breakdown",
            **COMMON_LAYOUT,
        )

        return fig

    col = (
        selected_col
        if selected_col in categorical_cols
        else categorical_cols[0]
    )

    counts = (
        df[col]
        .dropna()
        .value_counts()
        .head(10)
        .sort_values()
        .reset_index()
    )

    counts.columns = [
        col,
        "Count",
    ]

    fig = px.bar(
        counts,
        x="Count",
        y=col,
        orientation="h",
        text="Count",
        title=(
            f"📊 Top Categories in "
            f"<b>{col}</b>"
        ),
        labels={
            "Count": "Records",
            col: col,
        },
    )

    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b>"
            "<br>Records: %{x:,}"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        **COMMON_LAYOUT,
        showlegend=False,
        xaxis_title="Number of Records",
        yaxis_title="",
    )

    return fig


# =========================================================
# CHART 3 — CORRELATION / RELATIONSHIP
# =========================================================

def render_correlation_or_relationship(
    df: pd.DataFrame,
) -> go.Figure:
    """
    Multiple numeric columns:
        correlation heatmap.

    One numeric + categorical:
        average numeric metric by category.

    Otherwise:
        informative fallback.
    """

    types = analyze_dataframe_types(df)

    numeric_cols = types["numeric"]

    categorical_cols = types["categorical"]

    # -----------------------------------------------------
    # MULTIPLE NUMERIC COLUMNS
    # -----------------------------------------------------

    if len(numeric_cols) >= 2:

        corr = (
            df[numeric_cols]
            .corr()
            .round(2)
        )

        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            title=(
                "🔗 Numeric Feature "
                "<b>Correlation Matrix</b>"
            ),
            labels={
                "color": "Correlation"
            },
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
        )

        fig.update_layout(
            **COMMON_LAYOUT,
            coloraxis_colorbar=dict(
                title="Correlation",
            ),
        )

        return fig

    # -----------------------------------------------------
    # ONE NUMERIC + CATEGORY
    # -----------------------------------------------------

    if (
        len(numeric_cols) == 1
        and categorical_cols
    ):

        numeric_col = numeric_cols[0]

        category_col = (
            categorical_cols[0]
        )

        grouped = (
            df.groupby(
                category_col,
                dropna=False,
            )[numeric_col]
            .mean()
            .sort_values(
                ascending=False
            )
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            grouped,
            x=category_col,
            y=numeric_col,
            text_auto=".2f",
            title=(
                f"🔗 Average <b>{numeric_col}</b>"
                f" by <b>{category_col}</b>"
            ),
            labels={
                numeric_col: (
                    f"Average {numeric_col}"
                ),
                category_col: category_col,
            },
        )

        fig.update_traces(
            hovertemplate=(
                "<b>%{x}</b>"
                f"<br>Average {numeric_col}: "
                "%{y:,.2f}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            **COMMON_LAYOUT,
            showlegend=False,
        )

        return fig

    # -----------------------------------------------------
    # FALLBACK
    # -----------------------------------------------------

    fig = go.Figure()

    fig.add_annotation(
        text=(
            "Not enough numeric data "
            "for relationship analysis"
        ),
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=16),
    )

    fig.update_layout(
        title="🔗 Relationship Analysis",
        **COMMON_LAYOUT,
    )

    return fig


# =========================================================
# CHART 4 — ADAPTIVE TREND / GROUP COMPARISON
# =========================================================

def render_trend_or_group_comparison(
    df: pd.DataFrame,
) -> go.Figure:
    """
    Visual 4.

    If datetime + numeric columns exist:
        Creates an adaptive time-series chart.

    The time interval changes according to the
    amount of time covered by the dataset.

    If no datetime column exists:
        Creates a category comparison chart.
    """

    types = analyze_dataframe_types(df)

    datetime_cols = types["datetime"]

    numeric_cols = types["numeric"]

    categorical_cols = types["categorical"]

    # =====================================================
    # TIME SERIES
    # =====================================================

    if datetime_cols and numeric_cols:

        date_col = datetime_cols[0]

        numeric_col = numeric_cols[0]

        temp_df = df.copy()

        # -------------------------------------------------
        # Convert date column
        # -------------------------------------------------

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore"
            )

            temp_df[date_col] = pd.to_datetime(
                temp_df[date_col],
                errors="coerce",
            )

        # -------------------------------------------------
        # Convert numeric column
        # -------------------------------------------------

        temp_df[numeric_col] = pd.to_numeric(
            temp_df[numeric_col],
            errors="coerce",
        )

        # -------------------------------------------------
        # Remove invalid values
        # -------------------------------------------------

        temp_df = temp_df.dropna(
            subset=[
                date_col,
                numeric_col,
            ]
        )

        temp_df = temp_df.sort_values(
            date_col
        )

        # -------------------------------------------------
        # No usable data
        # -------------------------------------------------

        if temp_df.empty:

            fig = go.Figure()

            fig.add_annotation(
                text=(
                    "No valid time-series "
                    "data available"
                ),
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=16),
            )

            fig.update_layout(
                title="⏳ Trend Over Time",
                **COMMON_LAYOUT,
            )

            return fig

        # -------------------------------------------------
        # Determine dataset time span
        # -------------------------------------------------

        first_time = temp_df[date_col].min()

        last_time = temp_df[date_col].max()

        time_span_seconds = (
            last_time - first_time
        ).total_seconds()

        # =================================================
        # ADAPTIVE TIME GRANULARITY
        # =================================================

        if time_span_seconds <= 30 * 60:

            # Up to 30 minutes
            frequency = "1min"

            frequency_name = (
                "1-minute"
            )

            x_format = "%H:%M"

        elif time_span_seconds <= 6 * 60 * 60:

            # Up to 6 hours
            frequency = "5min"

            frequency_name = (
                "5-minute"
            )

            x_format = "%H:%M"

        elif time_span_seconds <= 2 * 24 * 60 * 60:

            # Up to 2 days
            frequency = "1h"

            frequency_name = "hourly"

            x_format = "%d %b %H:%M"

        elif time_span_seconds <= 90 * 24 * 60 * 60:

            # Up to 90 days
            frequency = "1D"

            frequency_name = "daily"

            x_format = "%d %b"

        elif time_span_seconds <= 365 * 24 * 60 * 60:

            # Up to one year
            frequency = "1W"

            frequency_name = "weekly"

            x_format = "%d %b"

        else:

            # Very long historical datasets
            frequency = "90D"

            frequency_name = "quarterly"

            x_format = "%b %Y"

        # =================================================
        # CREATE TIME BUCKETS
        # =================================================

        trend_df = (
            temp_df
            .set_index(date_col)[numeric_col]
            .resample(frequency)
            .mean()
            .dropna()
            .reset_index()
        )

        # -------------------------------------------------
        # If only one bucket exists, use actual timestamps
        # -------------------------------------------------

        if (
            len(trend_df) <= 1
            and len(temp_df) > 1
        ):

            trend_df = temp_df[
                [
                    date_col,
                    numeric_col,
                ]
            ].copy()

            frequency_name = "actual time"

            x_format = "%H:%M:%S"

        # =================================================
        # CREATE LINE CHART
        # =================================================

        fig = px.line(
            trend_df,
            x=date_col,
            y=numeric_col,
            markers=True,
            title=(
                f"⏳ <b>{numeric_col}</b> "
                "Trend Over Time"
            ),
            labels={
                date_col: "Time",
                numeric_col: (
                    f"Average {numeric_col}"
                ),
            },
        )

        # =================================================
        # STYLE LINE
        # =================================================

        fig.update_traces(
            line=dict(width=3),
            marker=dict(size=7),
            hovertemplate=(
                "<b>%{x}</b>"
                f"<br>Average {numeric_col}: "
                "%{y:,.2f}"
                "<extra></extra>"
            ),
        )

        # =================================================
        # X AXIS
        # =================================================

        fig.update_xaxes(
            tickformat=x_format,
            title=(
                f"Time ({frequency_name})"
            ),
            showgrid=True,
        )

        # =================================================
        # Y AXIS
        # =================================================

        fig.update_yaxes(
            title=(
                f"Average {numeric_col}"
            ),
            showgrid=True,
        )

        # =================================================
        # FINAL LAYOUT
        # =================================================

        fig.update_layout(
            template="plotly_white",
            height=420,
            margin=dict(
                l=50,
                r=35,
                t=70,
                b=55,
            ),
            showlegend=False,
            hovermode="x unified",
        )

        return fig

    # =====================================================
    # CATEGORY COMPARISON
    # =====================================================

    if (
        categorical_cols
        and numeric_cols
    ):

        category_col = (
            categorical_cols[0]
        )

        numeric_col = numeric_cols[0]

        grouped = (
            df.groupby(
                category_col,
                dropna=False,
            )[numeric_col]
            .agg(
                Total="sum",
                Average="mean",
            )
            .sort_values(
                "Total",
                ascending=False,
            )
            .head(8)
            .reset_index()
        )

        fig = go.Figure()

        # -------------------------------------------------
        # TOTAL
        # -------------------------------------------------

        fig.add_trace(
            go.Bar(
                x=grouped[category_col],
                y=grouped["Total"],
                name=(
                    f"Total {numeric_col}"
                ),
                hovertemplate=(
                    "<b>%{x}</b>"
                    "<br>Total: %{y:,.2f}"
                    "<extra></extra>"
                ),
            )
        )

        # -------------------------------------------------
        # AVERAGE
        # -------------------------------------------------

        fig.add_trace(
            go.Scatter(
                x=grouped[category_col],
                y=grouped["Average"],
                name=(
                    f"Average {numeric_col}"
                ),
                mode="lines+markers",
                yaxis="y2",
                hovertemplate=(
                    "<b>%{x}</b>"
                    "<br>Average: %{y:,.2f}"
                    "<extra></extra>"
                ),
            )
        )

        # -------------------------------------------------
        # LAYOUT
        # -------------------------------------------------

        fig.update_layout(
            title=(
                f"📊 <b>{numeric_col}</b> "
                f"by <b>{category_col}</b>"
            ),
            template="plotly_white",
            height=420,
            margin=dict(
                l=50,
                r=65,
                t=70,
                b=55,
            ),
            yaxis=dict(
                title=(
                    f"Total {numeric_col}"
                ),
            ),
            yaxis2=dict(
                title=(
                    f"Average {numeric_col}"
                ),
                overlaying="y",
                side="right",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )

        return fig

    # =====================================================
    # FALLBACK
    # =====================================================

    fig = go.Figure()

    fig.add_annotation(
        text=(
            "Not enough compatible columns "
            "for trend analysis"
        ),
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=16),
    )

    fig.update_layout(
        title="⏳ Trend Analysis",
        template="plotly_white",
        height=420,
    )

    return fig