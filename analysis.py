"""Analytical computations for placement KPIs, branches, companies, and CGPA trends."""

from __future__ import annotations

import pandas as pd


def get_placed_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return only records representing valid placement offers."""
    if df.empty:
        return df.copy()
    if "Placement_Status" in df.columns:
        return df[df["Placement_Status"] == "Placed"].copy()
    return df[(df["Company"] != "Not Placed") & (df["Package"] > 0)].copy()


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Calculate core KPI metrics for the dashboard."""
    if df.empty:
        return {
            "total_students": 0,
            "total_offers": 0,
            "total_companies": 0,
            "average_package": 0.0,
            "median_package": 0.0,
            "highest_package": 0.0,
            "num_branches": 0,
            "placement_rate": 0.0,
        }

    placed = get_placed_records(df)
    total_students = int(len(df))
    total_offers = int(len(placed))
    total_companies = int(placed["Company"].nunique()) if total_offers > 0 else 0
    avg_pkg = float(placed["Package"].mean()) if total_offers > 0 else 0.0
    med_pkg = float(placed["Package"].median()) if total_offers > 0 else 0.0
    max_pkg = float(placed["Package"].max()) if total_offers > 0 else 0.0
    num_branches = int(df["Branch"].nunique())
    placement_rate = (total_offers / total_students * 100.0) if total_students > 0 else 0.0

    return {
        "total_students": total_students,
        "total_offers": total_offers,
        "total_companies": total_companies,
        "average_package": round(avg_pkg, 2),
        "median_package": round(med_pkg, 2),
        "highest_package": round(max_pkg, 2),
        "num_branches": num_branches,
        "placement_rate": round(placement_rate, 1),
    }


def compute_branch_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute branch-level placement counts, rates, CGPA, and package statistics."""
    columns = [
        "Branch",
        "Total_Students",
        "Total_Offers",
        "Placement_Rate (%)",
        "Average_Package",
        "Median_Package",
        "Highest_Package",
        "Lowest_Package",
        "Average_CGPA",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    placed = get_placed_records(df)

    overall_stats = (
        df.groupby("Branch", as_index=False)
        .agg(
            Total_Students=("CGPA", "count"),
            Average_CGPA=("CGPA", "mean"),
        )
    )

    if placed.empty:
        merged = overall_stats.copy()
        merged["Total_Offers"] = 0
        merged["Average_Package"] = 0.0
        merged["Median_Package"] = 0.0
        merged["Highest_Package"] = 0.0
        merged["Lowest_Package"] = 0.0
    else:
        placed_stats = (
            placed.groupby("Branch", as_index=False)
            .agg(
                Total_Offers=("Package", "count"),
                Average_Package=("Package", "mean"),
                Median_Package=("Package", "median"),
                Highest_Package=("Package", "max"),
                Lowest_Package=("Package", "min"),
            )
        )
        merged = overall_stats.merge(placed_stats, on="Branch", how="left")
        for col in (
            "Total_Offers",
            "Average_Package",
            "Median_Package",
            "Highest_Package",
            "Lowest_Package",
        ):
            merged[col] = merged[col].fillna(0)

    merged["Total_Offers"] = merged["Total_Offers"].astype(int)
    merged["Placement_Rate (%)"] = (
        merged["Total_Offers"] / merged["Total_Students"] * 100.0
    ).round(1)

    for col in (
        "Average_Package",
        "Median_Package",
        "Highest_Package",
        "Lowest_Package",
        "Average_CGPA",
    ):
        merged[col] = merged[col].astype(float).round(2)

    merged = merged[columns].sort_values(
        by=["Average_Package", "Total_Offers"], ascending=[False, False]
    )
    return merged.reset_index(drop=True)


def compute_company_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute company-wise offers, package statistics, and hired branches."""
    columns = [
        "Company",
        "Offers",
        "Average_Package",
        "Highest_Package",
        "Lowest_Package",
        "Average_CGPA",
        "Branches_Hired",
    ]
    placed = get_placed_records(df)
    if placed.empty:
        return pd.DataFrame(columns=columns)

    stats = (
        placed.groupby("Company", as_index=False)
        .agg(
            Offers=("Package", "count"),
            Average_Package=("Package", "mean"),
            Highest_Package=("Package", "max"),
            Lowest_Package=("Package", "min"),
            Average_CGPA=("CGPA", "mean"),
            Branches_Hired=("Branch", lambda s: ", ".join(sorted(set(s)))),
        )
    )

    for col in ("Average_Package", "Highest_Package", "Lowest_Package", "Average_CGPA"):
        stats[col] = stats[col].astype(float).round(2)

    stats = stats[columns].sort_values(
        by=["Offers", "Average_Package"], ascending=[False, False]
    )
    return stats.reset_index(drop=True)


def compute_cgpa_summary(df: pd.DataFrame) -> tuple[dict[str, float | None], pd.DataFrame]:
    """Compute CGPA distribution summary, correlation, and CGPA band breakdown."""
    band_columns = [
        "CGPA_Band",
        "Students",
        "Offers",
        "Placement_Rate (%)",
        "Average_Package",
        "Highest_Package",
    ]
    if df.empty:
        return (
            {
                "mean_cgpa": 0.0,
                "median_cgpa": 0.0,
                "min_cgpa": 0.0,
                "max_cgpa": 0.0,
                "correlation": None,
            },
            pd.DataFrame(columns=band_columns),
        )

    placed = get_placed_records(df)
    correlation: float | None = None
    if len(placed) >= 2 and placed["CGPA"].nunique() > 1 and placed["Package"].nunique() > 1:
        corr_val = placed["CGPA"].corr(placed["Package"])
        if pd.notna(corr_val):
            correlation = round(float(corr_val), 3)

    summary = {
        "mean_cgpa": round(float(df["CGPA"].mean()), 2),
        "median_cgpa": round(float(df["CGPA"].median()), 2),
        "min_cgpa": round(float(df["CGPA"].min()), 2),
        "max_cgpa": round(float(df["CGPA"].max()), 2),
        "correlation": correlation,
    }

    bins = [-0.01, 6.999, 7.999, 8.999, 10.01]
    labels = ["Below 7.0", "7.0 – 7.99", "8.0 – 8.99", "9.0 – 10.0"]
    banded = df.copy()
    banded["CGPA_Band"] = pd.cut(
        banded["CGPA"], bins=bins, labels=labels, include_lowest=True
    )
    banded["Is_Offer"] = (banded["Company"] != "Not Placed") & (banded["Package"] > 0)

    band_rows: list[dict] = []
    for label in labels:
        subset = banded[banded["CGPA_Band"] == label]
        if subset.empty:
            continue
        placed_sub = subset[subset["Is_Offer"]]
        offers_count = int(len(placed_sub))
        students_count = int(len(subset))
        band_rows.append(
            {
                "CGPA_Band": label,
                "Students": students_count,
                "Offers": offers_count,
                "Placement_Rate (%)": round(offers_count / students_count * 100.0, 1),
                "Average_Package": round(float(placed_sub["Package"].mean()), 2)
                if offers_count > 0
                else 0.0,
                "Highest_Package": round(float(placed_sub["Package"].max()), 2)
                if offers_count > 0
                else 0.0,
            }
        )

    return summary, pd.DataFrame(band_rows, columns=band_columns)
