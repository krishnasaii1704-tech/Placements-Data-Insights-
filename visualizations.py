"""Interactive Plotly visualizations styled with the Navy Blue & White theme."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NAVY_DARK = "#0B2545"
NAVY_PRIMARY = "#134074"
BLUE_MEDIUM = "#1D5B9B"
BLUE_ACCENT = "#3B82F6"
BLUE_SOFT = "#93C5FD"
SLATE_TEXT = "#1E293B"
GRID_COLOR = "#E2E8F0"

BRANCH_PALETTE = [
    "#0B2545",
    "#1D5B9B",
    "#3B82F6",
    "#0EA5E9",
    "#6366F1",
    "#2563EB",
    "#0284C7",
    "#1E40AF",
]


def _apply_navy_theme(fig: go.Figure, title: str, height: int = 430) -> go.Figure:
    """Apply consistent navy-blue and white styling across all Plotly figures."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=17, color=NAVY_DARK, family="Inter, Segoe UI, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        height=height,
        margin=dict(l=24, r=24, t=56, b=36),
        paper_bgcolor="rgba(255, 255, 255, 0.95)",
        plot_bgcolor="rgba(248, 250, 252, 0.7)",
        font=dict(color=SLATE_TEXT, family="Inter, Segoe UI, sans-serif", size=12),
        hoverlabel=dict(
            bgcolor=NAVY_DARK,
            font_size=12,
            font_color="#FFFFFF",
            bordercolor=BLUE_ACCENT,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.7)",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", zeroline=False)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor="#CBD5E1", zeroline=False)
    return fig


def plot_branch_avg_package(branch_df: pd.DataFrame) -> go.Figure:
    """Create an interactive bar chart of average package per branch."""
    if branch_df.empty:
        return _apply_navy_theme(go.Figure(), "Average Package by Branch (No Data)")

    fig = px.bar(
        branch_df,
        x="Branch",
        y="Average_Package",
        text="Average_Package",
        color="Average_Package",
        color_continuous_scale=["#93C5FD", "#3B82F6", "#134074", "#0B2545"],
        custom_data=["Total_Offers", "Highest_Package", "Placement_Rate (%)", "Average_CGPA"],
    )
    fig.update_traces(
        texttemplate="%{text:.2f} LPA",
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Average Package: %{y:.2f} LPA<br>"
            "Highest Package: %{customdata[1]:.2f} LPA<br>"
            "Total Offers: %{customdata[0]}<br>"
            "Placement Rate: %{customdata[2]:.1f}%<br>"
            "Average CGPA: %{customdata[3]:.2f}<extra></extra>"
        ),
    )
    fig.update_coloraxes(showscale=False)
    fig.update_yaxes(title_text="Average Package (LPA)")
    fig.update_xaxes(title_text="Branch")
    return _apply_navy_theme(fig, "Average Package by Branch (LPA)")


def plot_branch_comparison(branch_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing Average, Median, and Highest package by branch."""
    if branch_df.empty:
        return _apply_navy_theme(go.Figure(), "Branch Package Comparison (No Data)")

    fig = go.Figure(
        data=[
            go.Bar(
                name="Average Package",
                x=branch_df["Branch"],
                y=branch_df["Average_Package"],
                marker_color=BLUE_MEDIUM,
                hovertemplate="<b>%{x}</b><br>Average: %{y:.2f} LPA<extra></extra>",
            ),
            go.Bar(
                name="Median Package",
                x=branch_df["Branch"],
                y=branch_df["Median_Package"],
                marker_color=BLUE_SOFT,
                hovertemplate="<b>%{x}</b><br>Median: %{y:.2f} LPA<extra></extra>",
            ),
            go.Bar(
                name="Highest Package",
                x=branch_df["Branch"],
                y=branch_df["Highest_Package"],
                marker_color=NAVY_DARK,
                hovertemplate="<b>%{x}</b><br>Highest: %{y:.2f} LPA<extra></extra>",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Package (LPA)")
    fig.update_xaxes(title_text="Branch")
    return _apply_navy_theme(fig, "Branch-wise Package Comparison (Avg vs Median vs Max)")


def plot_company_offers(company_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create an interactive horizontal bar chart of top recruiting companies by offer count."""
    if company_df.empty:
        return _apply_navy_theme(go.Figure(), "Top Recruiting Companies by Offers (No Data)")

    plot_df = company_df.head(top_n).sort_values(by=["Offers", "Average_Package"], ascending=[True, True])
    fig = px.bar(
        plot_df,
        x="Offers",
        y="Company",
        orientation="h",
        text="Offers",
        color="Average_Package",
        color_continuous_scale=["#93C5FD", "#3B82F6", "#134074", "#0B2545"],
        custom_data=["Average_Package", "Highest_Package", "Average_CGPA", "Branches_Hired"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Offers: %{x}<br>"
            "Average Package: %{customdata[0]:.2f} LPA<br>"
            "Highest Package: %{customdata[1]:.2f} LPA<br>"
            "Average CGPA: %{customdata[2]:.2f}<br>"
            "Branches: %{customdata[3]}<extra></extra>"
        ),
    )
    fig.update_coloraxes(colorbar_title="Avg LPA")
    fig.update_xaxes(title_text="Number of Offers", showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="", showgrid=False)
    return _apply_navy_theme(fig, f"Top {min(top_n, len(company_df))} Recruiting Companies by Offers")


def plot_company_packages(company_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create an interactive bar chart comparing average and highest packages by company."""
    if company_df.empty:
        return _apply_navy_theme(go.Figure(), "Company Package Overview (No Data)")

    plot_df = company_df.sort_values(by="Average_Package", ascending=False).head(top_n)
    fig = go.Figure(
        data=[
            go.Bar(
                name="Average Package",
                x=plot_df["Company"],
                y=plot_df["Average_Package"],
                marker_color=BLUE_ACCENT,
                hovertemplate="<b>%{x}</b><br>Average: %{y:.2f} LPA<extra></extra>",
            ),
            go.Bar(
                name="Highest Package",
                x=plot_df["Company"],
                y=plot_df["Highest_Package"],
                marker_color=NAVY_DARK,
                hovertemplate="<b>%{x}</b><br>Highest: %{y:.2f} LPA<extra></extra>",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Company", tickangle=-25)
    fig.update_yaxes(title_text="Package (LPA)")
    return _apply_navy_theme(fig, f"Top {min(top_n, len(company_df))} Companies by Compensation (LPA)")


def plot_cgpa_vs_package(placed_df: pd.DataFrame, show_trendline: bool = True) -> go.Figure:
    """Create an interactive scatter plot of CGPA vs Package with branch colors and trendline."""
    if placed_df.empty:
        return _apply_navy_theme(go.Figure(), "CGPA vs Package Relationship (No Data)")

    fig = px.scatter(
        placed_df,
        x="CGPA",
        y="Package",
        color="Branch",
        color_discrete_sequence=BRANCH_PALETTE,
        hover_data={"Branch": True, "Company": True, "CGPA": ":.2f", "Package": ":.2f"},
    )
    fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="#FFFFFF")))

    # Add linear trendline using NumPy without requiring statsmodels
    if show_trendline and len(placed_df) >= 2 and placed_df["CGPA"].nunique() > 1:
        coeffs = np.polyfit(placed_df["CGPA"], placed_df["Package"], 1)
        x_line = np.linspace(placed_df["CGPA"].min(), placed_df["CGPA"].max(), 50)
        y_line = coeffs[0] * x_line + coeffs[1]
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Linear Trend",
                line=dict(color=NAVY_DARK, width=2.5, dash="dash"),
                hovertemplate="Trendline<br>CGPA: %{x:.2f}<br>Est. Package: %{y:.2f} LPA<extra></extra>",
            )
        )

    fig.update_xaxes(title_text="CGPA", showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Package (LPA)")
    return _apply_navy_theme(fig, "CGPA vs Package Distribution by Branch", height=470)


def plot_actual_vs_predicted(
    comparison_df: pd.DataFrame,
    slope: float | None = None,
    intercept: float | None = None,
) -> go.Figure:
    """Create an interactive Actual vs Predicted package scatter chart with reference diagonal."""
    if comparison_df is None or comparison_df.empty:
        return _apply_navy_theme(go.Figure(), "Actual vs Predicted Package (No Data)")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=comparison_df["Actual_Package"],
            y=comparison_df["Predicted_Package"],
            mode="markers",
            name="Test Set Predictions",
            marker=dict(
                size=11,
                color=BLUE_ACCENT,
                opacity=0.88,
                line=dict(width=1.2, color=NAVY_DARK),
            ),
            customdata=np.stack(
                [
                    comparison_df["CGPA"],
                    comparison_df["Branch"],
                    comparison_df["Company"],
                    comparison_df["Absolute_Error"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{customdata[1]} – %{customdata[2]}</b><br>"
                "CGPA: %{customdata[0]:.2f}<br>"
                "Actual Package: %{x:.2f} LPA<br>"
                "Predicted Package: %{y:.2f} LPA<br>"
                "Abs Error: %{customdata[3]:.2f} LPA<extra></extra>"
            ),
        )
    )

    min_val = float(
        min(comparison_df["Actual_Package"].min(), comparison_df["Predicted_Package"].min())
    )
    max_val = float(
        max(comparison_df["Actual_Package"].max(), comparison_df["Predicted_Package"].max())
    )
    padding = max(0.5, (max_val - min_val) * 0.08)
    line_min = max(0.0, min_val - padding)
    line_max = max_val + padding

    fig.add_trace(
        go.Scatter(
            x=[line_min, line_max],
            y=[line_min, line_max],
            mode="lines",
            name="Ideal Fit (Actual = Predicted)",
            line=dict(color=NAVY_DARK, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    fig.update_xaxes(title_text="Actual Package (LPA)", showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Predicted Package (LPA)")

    subtitle = ""
    if slope is not None and intercept is not None:
        subtitle = f" (Model: {slope:.2f} × CGPA + {intercept:.2f})"
    return _apply_navy_theme(fig, f"Actual vs Predicted Package{subtitle}", height=450)


def plot_regression_fit(
    all_placed_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    slope: float,
    intercept: float,
) -> go.Figure:
    """Plot CGPA vs Package with the fitted Scikit-learn regression line."""
    if all_placed_df is None or all_placed_df.empty:
        return _apply_navy_theme(go.Figure(), "CGPA Regression Fit (No Data)")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=all_placed_df["CGPA"],
            y=all_placed_df["Package"],
            mode="markers",
            name="Historical Offers",
            marker=dict(size=8, color=BLUE_SOFT, line=dict(width=1, color=BLUE_MEDIUM)),
            customdata=np.stack([all_placed_df["Branch"], all_placed_df["Company"]], axis=-1),
            hovertemplate=(
                "<b>%{customdata[0]} – %{customdata[1]}</b><br>"
                "CGPA: %{x:.2f}<br>"
                "Package: %{y:.2f} LPA<extra></extra>"
            ),
        )
    )

    if comparison_df is not None and not comparison_df.empty:
        fig.add_trace(
            go.Scatter(
                x=comparison_df["CGPA"],
                y=comparison_df["Actual_Package"],
                mode="markers",
                name="Test Set Actual",
                marker=dict(size=10, color=BLUE_ACCENT, symbol="diamond", line=dict(width=1, color=NAVY_DARK)),
                hovertemplate="Test Sample<br>CGPA: %{x:.2f}<br>Actual: %{y:.2f} LPA<extra></extra>",
            )
        )

    x_vals = np.linspace(float(all_placed_df["CGPA"].min()), float(all_placed_df["CGPA"].max()), 60)
    y_vals = np.maximum(slope * x_vals + intercept, 0.0)
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            name="Regression Fit",
            line=dict(color=NAVY_DARK, width=3),
            hovertemplate="Regression Line<br>CGPA: %{x:.2f}<br>Predicted: %{y:.2f} LPA<extra></extra>",
        )
    )

    fig.update_xaxes(title_text="CGPA", showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Package (LPA)")
    return _apply_navy_theme(fig, "Linear Regression Fit: CGPA vs Estimated Package", height=430)
