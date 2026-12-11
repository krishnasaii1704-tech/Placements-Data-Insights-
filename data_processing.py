"""Data loading, validation, cleaning, and filtering utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = ("Branch", "CGPA", "Company", "Package")
UNPLACED_LABELS: set[str] = {
    "not placed",
    "unplaced",
    "none",
    "na",
    "n/a",
    "nil",
    "-",
    "no offer",
}
EMPTY_TEXT_MARKERS: set[str] = {"", "nan", "null", "none", "na", "n/a"}


@dataclass
class DataQualitySummary:
    """Summary of validation and cleaning steps applied to an uploaded dataset."""

    raw_rows: int
    cleaned_rows: int
    duplicates_removed: int
    missing_values_handled: int
    invalid_rows_dropped: int
    placed_records: int
    unplaced_records: int
    warnings: list[str] = field(default_factory=list)


def load_csv_file(source: str | Path | Any) -> pd.DataFrame:
    """Load a CSV file from a path or uploaded file-like object with encoding fallback."""
    if source is None:
        raise ValueError("No CSV file was provided.")

    # Reset stream pointer if reading from an uploaded file object
    if hasattr(source, "seek"):
        source.seek(0)

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=encoding)
            if df.empty and len(df.columns) == 0:
                raise ValueError("The uploaded CSV file is empty.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file contains no data or headers.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                "Could not parse the CSV file. Please verify it is a valid comma-separated file."
            ) from exc
        except Exception as exc:
            raise ValueError(f"Failed to read CSV file: {exc}") from exc

    raise ValueError(f"Could not decode CSV file with supported encodings: {last_error}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize required column names case-insensitively and validate presence."""
    if df is None or (df.empty and len(df.columns) == 0):
        raise ValueError("The dataset is empty.")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    lower_to_actual: dict[str, str] = {}
    for col in cleaned.columns:
        lower_col = col.lower()
        if lower_col in {req.lower() for req in REQUIRED_COLUMNS} and lower_col in lower_to_actual:
            raise ValueError(
                f"Duplicate column detected for '{col}'. Please ensure each required column appears only once."
            )
        lower_to_actual.setdefault(lower_col, col)
    rename_map: dict[str, str] = {}
    missing_cols: list[str] = []

    for req in REQUIRED_COLUMNS:
        match = lower_to_actual.get(req.lower())
        if match is None:
            missing_cols.append(req)
        else:
            rename_map[match] = req

    if missing_cols:
        found_cols = ", ".join(cleaned.columns) if len(cleaned.columns) else "None"
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}. "
            f"Found columns: {found_cols}."
        )

    cleaned = cleaned.rename(columns=rename_map)
    return cleaned[list(REQUIRED_COLUMNS)].copy()


def _clean_text_series(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert empty/null-like string markers to NaN."""
    as_str = series.astype(str).str.strip()
    is_missing = series.isna() | as_str.str.lower().isin(EMPTY_TEXT_MARKERS)
    return as_str.where(~is_missing, np.nan)


def clean_and_validate_data(
    raw_df: pd.DataFrame,
    impute_missing: bool = False,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, DataQualitySummary]:
    """Validate, standardize, clean missing values, and remove duplicate records."""
    df = normalize_columns(raw_df)
    raw_rows = len(df)
    if raw_rows == 0:
        raise ValueError("The uploaded CSV has headers but contains 0 data rows.")

    warnings: list[str] = []
    missing_handled = 0

    df["Branch"] = _clean_text_series(df["Branch"])
    df["Company"] = _clean_text_series(df["Company"])

    # Coerce numeric columns safely
    raw_cgpa_missing = df["CGPA"].isna().sum()
    raw_pkg_missing = df["Package"].isna().sum()

    df["CGPA"] = pd.to_numeric(df["CGPA"], errors="coerce")
    df["Package"] = pd.to_numeric(df["Package"], errors="coerce")

    coerced_cgpa = int(df["CGPA"].isna().sum() - raw_cgpa_missing)
    coerced_pkg = int(df["Package"].isna().sum() - raw_pkg_missing)
    if coerced_cgpa > 0:
        warnings.append(
            f"{coerced_cgpa} non-numeric CGPA value(s) were converted to missing."
        )
    if coerced_pkg > 0:
        warnings.append(
            f"{coerced_pkg} non-numeric Package value(s) were converted to missing."
        )

    # Validate realistic bounds for CGPA (0 - 10) and Package (>= 0)
    invalid_cgpa_mask = df["CGPA"].notna() & ((df["CGPA"] < 0) | (df["CGPA"] > 10))
    if invalid_cgpa_mask.any():
        count = int(invalid_cgpa_mask.sum())
        warnings.append(
            f"{count} record(s) had CGPA outside the valid 0.0–10.0 range and were flagged as invalid."
        )
        df.loc[invalid_cgpa_mask, "CGPA"] = np.nan

    negative_pkg_mask = df["Package"].notna() & (df["Package"] < 0)
    if negative_pkg_mask.any():
        count = int(negative_pkg_mask.sum())
        warnings.append(
            f"{count} record(s) had negative Package values and were flagged as invalid."
        )
        df.loc[negative_pkg_mask, "Package"] = np.nan

    # Standardize unplaced markers in Company
    unplaced_company_mask = df["Company"].notna() & df["Company"].str.lower().isin(
        UNPLACED_LABELS
    )
    if unplaced_company_mask.any():
        df.loc[unplaced_company_mask, "Company"] = "Not Placed"
        missing_pkg_for_unplaced = unplaced_company_mask & df["Package"].isna()
        if missing_pkg_for_unplaced.any():
            df.loc[missing_pkg_for_unplaced, "Package"] = 0.0
            missing_handled += int(missing_pkg_for_unplaced.sum())

    # Handle missing Branch
    missing_branch_mask = df["Branch"].isna()
    if missing_branch_mask.any():
        count = int(missing_branch_mask.sum())
        df.loc[missing_branch_mask, "Branch"] = "Unspecified"
        missing_handled += count
        warnings.append(f"{count} missing Branch value(s) were filled as 'Unspecified'.")

    # Handle missing Company when Package is known
    missing_company_zero_pkg = df["Company"].isna() & (df["Package"] == 0)
    if missing_company_zero_pkg.any():
        count = int(missing_company_zero_pkg.sum())
        df.loc[missing_company_zero_pkg, "Company"] = "Not Placed"
        missing_handled += count

    missing_company_pos_pkg = df["Company"].isna() & (df["Package"] > 0)
    if missing_company_pos_pkg.any():
        count = int(missing_company_pos_pkg.sum())
        df.loc[missing_company_pos_pkg, "Company"] = "Unspecified Company"
        missing_handled += count
        warnings.append(
            f"{count} missing Company name(s) with positive package were labelled 'Unspecified Company'."
        )

    # Optionally impute missing CGPA / Package, otherwise drop unrecoverable rows
    if impute_missing:
        if df["CGPA"].isna().any() and df["CGPA"].notna().any():
            cgpa_median = float(df["CGPA"].median())
            count = int(df["CGPA"].isna().sum())
            df["CGPA"] = df["CGPA"].fillna(round(cgpa_median, 2))
            missing_handled += count
            warnings.append(
                f"{count} missing CGPA value(s) were imputed using median ({cgpa_median:.2f})."
            )

        placed_mask = df["Company"].notna() & (df["Company"] != "Not Placed")
        missing_placed_pkg = placed_mask & df["Package"].isna()
        if missing_placed_pkg.any():
            valid_placed_pkgs = df.loc[placed_mask & df["Package"].notna(), "Package"]
            if not valid_placed_pkgs.empty:
                pkg_median = float(valid_placed_pkgs.median())
                count = int(missing_placed_pkg.sum())
                df.loc[missing_placed_pkg, "Package"] = round(pkg_median, 2)
                missing_handled += count
                warnings.append(
                    f"{count} missing Package value(s) were imputed using placed median ({pkg_median:.2f})."
                )

    before_drop = len(df)
    df = df.dropna(subset=["Branch", "CGPA", "Company", "Package"]).copy()
    invalid_rows_dropped = before_drop - len(df)
    if invalid_rows_dropped > 0:
        warnings.append(
            f"{invalid_rows_dropped} incomplete or invalid row(s) were removed."
        )

    duplicates_removed = 0
    if drop_duplicates and not df.empty:
        before_dedup = len(df)
        df = df.drop_duplicates(subset=["Branch", "CGPA", "Company", "Package"]).copy()
        duplicates_removed = before_dedup - len(df)
        if duplicates_removed > 0:
            warnings.append(
                f"{duplicates_removed} exact duplicate record(s) were removed."
            )

    if df.empty:
        raise ValueError(
            "No valid placement records remained after cleaning. "
            "Check that CGPA (0–10) and Package (>= 0) contain valid numeric values."
        )

    df["Branch"] = df["Branch"].astype(str).str.strip()
    df["Company"] = df["Company"].astype(str).str.strip()
    df["CGPA"] = df["CGPA"].astype(float).round(2)
    df["Package"] = df["Package"].astype(float).round(2)
    df["Placement_Status"] = np.where(
        (df["Company"] != "Not Placed") & (df["Package"] > 0),
        "Placed",
        "Not Placed",
    )
    df = df.reset_index(drop=True)

    placed_count = int((df["Placement_Status"] == "Placed").sum())
    unplaced_count = int((df["Placement_Status"] == "Not Placed").sum())

    summary = DataQualitySummary(
        raw_rows=raw_rows,
        cleaned_rows=len(df),
        duplicates_removed=duplicates_removed,
        missing_values_handled=missing_handled,
        invalid_rows_dropped=invalid_rows_dropped,
        placed_records=placed_count,
        unplaced_records=unplaced_count,
        warnings=warnings,
    )
    return df, summary


def filter_by_min_cgpa(df: pd.DataFrame, min_cgpa: float) -> pd.DataFrame:
    """Return records with CGPA greater than or equal to min_cgpa."""
    if df.empty:
        return df.copy()
    return df[df["CGPA"] >= float(min_cgpa)].copy().reset_index(drop=True)
