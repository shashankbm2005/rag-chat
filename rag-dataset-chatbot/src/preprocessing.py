"""Dataset preprocessing, missing-value handling, deduplication, and text formatting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.data_loader import DatasetError, LoadedDataset

# Columns that hold provenance or constant demonstration notices rather than content to search
METADATA_ONLY_COLUMNS = {"data_notice", "notice", "disclaimer"}
ID_COLUMN_CANDIDATES = ("id", "record_id", "faq_id", "row_id", "sno", "sl_no")
SOURCE_COLUMN_CANDIDATES = ("source", "reference", "document", "origin")
CATEGORY_COLUMN_CANDIDATES = ("category", "topic", "section", "department", "type")


@dataclass
class DocumentRecord:
    """Single preprocessed dataset record mapped to an embedding vector."""

    doc_index: int
    row_id: str
    original_row_number: int
    source: str
    dataset_name: str
    category: str
    searchable_text: str
    raw_record: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessingSummary:
    """Metrics and warnings collected during dataset preprocessing."""

    raw_rows: int
    empty_rows_removed: int
    duplicates_removed: int
    processed_rows: int
    columns_used: list[str]
    warnings: list[str] = field(default_factory=list)


def _clean_cell_value(value: Any) -> str:
    """Convert any Pandas cell value into a clean stripped string without losing numbers/booleans."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    if isinstance(value, (list, dict)):
        text = str(value).strip()
    else:
        text = str(value).strip()

    if text.lower() in {"nan", "none", "null", "n/a", "<na>"}:
        return ""
    # Collapse internal newlines/tabs cleanly for embedding quality
    return " ".join(text.split())


def _find_matching_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """Return the actual column name matching one of the candidate names (case-insensitive)."""
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _build_searchable_text(
    cleaned_row: dict[str, str],
    columns: list[str],
    id_col: str | None,
    source_col: str | None,
) -> str:
    """Convert a dataset record into structured, meaningful text for embedding."""
    lower_to_col = {col.lower(): col for col in columns}
    parts: list[str] = []
    used_cols: set[str] = set()

    # Place category, question, and answer first when available (FAQ-style datasets)
    for priority_key, label in (
        ("category", "Category"),
        ("topic", "Topic"),
        ("title", "Title"),
        ("question", "Question"),
        ("answer", "Answer"),
    ):
        actual_col = lower_to_col.get(priority_key)
        if actual_col and actual_col not in used_cols:
            val = cleaned_row.get(actual_col, "")
            if val:
                parts.append(f"{label}: {val}")
                used_cols.add(actual_col)

    # Include every remaining informative column so no useful data is discarded
    for col in columns:
        if col in used_cols:
            continue
        if col.lower() in METADATA_ONLY_COLUMNS:
            continue
        if col == id_col or col == source_col:
            continue
        val = cleaned_row.get(col, "")
        if val:
            pretty_col = col.replace("_", " ").strip().title()
            parts.append(f"{pretty_col}: {val}")
            used_cols.add(col)

    return " | ".join(parts)


def preprocess_dataset(
    loaded_dataset: LoadedDataset,
) -> tuple[list[DocumentRecord], PreprocessingSummary]:
    """Clean missing values, remove duplicates, and produce DocumentRecords."""
    df = loaded_dataset.dataframe
    if df is None or df.empty:
        raise DatasetError("Cannot preprocess an empty dataset.")

    columns = list(df.columns)
    id_col = _find_matching_column(columns, ID_COLUMN_CANDIDATES)
    source_col = _find_matching_column(columns, SOURCE_COLUMN_CANDIDATES)
    category_col = _find_matching_column(columns, CATEGORY_COLUMN_CANDIDATES)

    # Preserve original 1-based row numbers before filtering
    records_list: list[DocumentRecord] = []
    seen_texts: set[str] = set()
    empty_rows_removed = 0
    duplicates_removed = 0
    warnings: list[str] = []

    missing_cell_count = 0

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        cleaned_row: dict[str, str] = {}
        for col in columns:
            val = _clean_cell_value(row[col])
            if not val:
                missing_cell_count += 1
            cleaned_row[col] = val

        searchable_text = _build_searchable_text(
            cleaned_row=cleaned_row,
            columns=columns,
            id_col=id_col,
            source_col=source_col,
        )

        # Fallback: if all non-id/non-source columns were empty, check if anything informative exists
        if not searchable_text:
            fallback_parts = [
                f"{col}: {val}"
                for col, val in cleaned_row.items()
                if val and col.lower() not in METADATA_ONLY_COLUMNS
            ]
            searchable_text = " | ".join(fallback_parts)

        if not searchable_text:
            empty_rows_removed += 1
            continue

        dedup_key = searchable_text.casefold()
        if dedup_key in seen_texts:
            duplicates_removed += 1
            continue
        seen_texts.add(dedup_key)

        row_id = cleaned_row.get(id_col, "") if id_col else ""
        if not row_id:
            row_id = f"ROW-{idx:03d}"

        row_source = cleaned_row.get(source_col, "") if source_col else ""
        if not row_source:
            row_source = loaded_dataset.source_name

        category = cleaned_row.get(category_col, "") if category_col else ""

        records_list.append(
            DocumentRecord(
                doc_index=len(records_list),
                row_id=row_id,
                original_row_number=idx,
                source=row_source,
                dataset_name=loaded_dataset.source_name,
                category=category,
                searchable_text=searchable_text,
                raw_record=cleaned_row,
            )
        )

    if not records_list:
        raise DatasetError(
            "No usable records remained after removing empty and duplicate rows."
        )

    if empty_rows_removed > 0:
        warnings.append(f"Removed {empty_rows_removed} completely empty row(s).")
    if duplicates_removed > 0:
        warnings.append(f"Removed {duplicates_removed} duplicate record(s).")
    if missing_cell_count > 0:
        warnings.append(
            f"Handled {missing_cell_count} missing/empty cell(s) while retaining available fields."
        )

    informative_columns = [
        col for col in columns if col.lower() not in METADATA_ONLY_COLUMNS
    ]

    summary = PreprocessingSummary(
        raw_rows=len(df),
        empty_rows_removed=empty_rows_removed,
        duplicates_removed=duplicates_removed,
        processed_rows=len(records_list),
        columns_used=informative_columns or columns,
        warnings=warnings,
    )

    return records_list, summary
