"""Dataset loading and column validation for CSV and JSON files."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Sequence, Union

import pandas as pd


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or fails validation."""


@dataclass
class LoadedDataset:
    """Container for a validated raw dataset loaded via Pandas."""

    dataframe: pd.DataFrame
    source_name: str
    file_format: str
    raw_row_count: int
    columns: list[str]


FileSource = Union[str, Path, BinaryIO, io.BytesIO, io.StringIO]


def _detect_format(source_name: str) -> str:
    """Determine dataset format ('csv' or 'json') from file extension."""
    suffix = Path(source_name).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    raise DatasetError(
        f"Unsupported file format '{suffix or 'unknown'}'. "
        "Please provide a valid .csv or .json dataset file."
    )


def _read_raw_bytes(file_source: FileSource, filename: str | None = None) -> tuple[bytes, str]:
    """Read raw bytes and resolve a display filename from path or stream."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise DatasetError(f"Dataset file not found: {path}")
        if not path.is_file():
            raise DatasetError(f"Dataset path is not a file: {path}")
        raw_bytes = path.read_bytes()
        resolved_name = filename or path.name
    else:
        resolved_name = filename or getattr(file_source, "name", None) or "uploaded_dataset"
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        content = file_source.read()
        if isinstance(content, str):
            raw_bytes = content.encode("utf-8")
        elif isinstance(content, (bytes, bytearray)):
            raw_bytes = bytes(content)
        else:
            raise DatasetError("Unsupported file stream type for dataset loading.")

    if not raw_bytes or not raw_bytes.strip():
        raise DatasetError(f"The dataset file '{resolved_name}' is empty.")

    return raw_bytes, resolved_name


def _decode_text(raw_bytes: bytes, source_name: str) -> str:
    """Decode bytes using UTF-8 (with BOM handling) and fallback encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DatasetError(
        f"Unable to decode '{source_name}'. Please save the file using UTF-8 encoding."
    )


def _load_csv_dataframe(text_content: str, source_name: str) -> pd.DataFrame:
    """Parse CSV text into a Pandas DataFrame with clear error handling."""
    try:
        df = pd.read_csv(io.StringIO(text_content), dtype=object, keep_default_na=True)
    except pd.errors.EmptyDataError as exc:
        raise DatasetError(f"CSV file '{source_name}' contains no columns or data.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetError(
            f"Malformed CSV in '{source_name}': {exc}"
        ) from exc
    except Exception as exc:
        raise DatasetError(f"Failed to read CSV file '{source_name}': {exc}") from exc
    return df


def _extract_json_records(parsed: Any, source_name: str) -> pd.DataFrame:
    """Convert parsed JSON structures into a Pandas DataFrame."""
    if isinstance(parsed, list):
        if not parsed:
            raise DatasetError(f"JSON file '{source_name}' contains an empty list.")
        if all(isinstance(item, dict) for item in parsed):
            return pd.json_normalize(parsed)
        return pd.DataFrame({"value": parsed})

    if isinstance(parsed, dict):
        # Support common wrapper objects such as {"records": [...]} or {"data": [...]}
        for key in ("records", "data", "items", "rows", "faqs", "faq", "entries"):
            candidate = parsed.get(key)
            if isinstance(candidate, list):
                if not candidate:
                    raise DatasetError(
                        f"JSON field '{key}' in '{source_name}' is empty."
                    )
                if all(isinstance(item, dict) for item in candidate):
                    return pd.json_normalize(candidate)
                return pd.DataFrame({key: candidate})

        # Support single-level dict of record dictionaries or scalar values
        if all(isinstance(v, dict) for v in parsed.values()) and parsed:
            records = [{"record_key": k, **v} for k, v in parsed.items()]
            return pd.json_normalize(records)
        if parsed:
            return pd.json_normalize([parsed])
        raise DatasetError(f"JSON file '{source_name}' contains an empty object.")

    raise DatasetError(
        f"Unsupported JSON structure in '{source_name}'. "
        "Expected an array of objects or an object containing records."
    )


def _load_json_dataframe(text_content: str, source_name: str) -> pd.DataFrame:
    """Parse standard JSON or JSON Lines (NDJSON) into a Pandas DataFrame."""
    try:
        parsed = json.loads(text_content)
        return _extract_json_records(parsed, source_name)
    except json.JSONDecodeError:
        # Attempt NDJSON (one JSON object per non-empty line)
        lines = [line.strip() for line in text_content.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                ndjson_records = [json.loads(line) for line in lines]
                return _extract_json_records(ndjson_records, source_name)
            except Exception:
                pass
        raise DatasetError(
            f"Malformed JSON in '{source_name}'. Please verify JSON syntax."
        )


def validate_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Validate and normalize DataFrame column headers without losing data."""
    if df is None or df.empty:
        raise DatasetError("The dataset contains zero rows.")

    cleaned_df = df.copy()
    normalized_cols: list[str] = []
    seen_counts: dict[str, int] = {}

    for idx, col in enumerate(cleaned_df.columns):
        col_name = str(col).strip() if col is not None else ""
        if not col_name or col_name.lower().startswith("unnamed:"):
            # Keep unnamed column if it actually contains values; drop only if completely empty
            series = cleaned_df.iloc[:, idx]
            has_data = series.dropna().astype(str).str.strip().ne("").any()
            col_name = f"column_{idx + 1}" if has_data else f"__drop_empty_{idx}"

        if not col_name.startswith("__drop_empty_"):
            count = seen_counts.get(col_name, 0)
            seen_counts[col_name] = count + 1
            if count > 0:
                col_name = f"{col_name}_{count + 1}"
        normalized_cols.append(col_name)

    cleaned_df.columns = normalized_cols
    drop_cols = [c for c in cleaned_df.columns if c.startswith("__drop_empty_")]
    if drop_cols:
        cleaned_df = cleaned_df.drop(columns=drop_cols)

    if cleaned_df.shape[1] == 0:
        raise DatasetError("The dataset has no valid non-empty columns.")

    if required_columns:
        lower_to_actual = {c.lower(): c for c in cleaned_df.columns}
        missing = [req for req in required_columns if req.lower() not in lower_to_actual]
        if missing:
            raise DatasetError(
                f"Dataset is missing required column(s): {', '.join(missing)}. "
                f"Found columns: {', '.join(cleaned_df.columns)}"
            )

    return cleaned_df


def load_dataset(
    file_source: FileSource,
    filename: str | None = None,
    required_columns: Sequence[str] | None = None,
) -> LoadedDataset:
    """Load and validate a CSV or JSON dataset into a LoadedDataset object."""
    raw_bytes, source_name = _read_raw_bytes(file_source, filename=filename)
    file_format = _detect_format(source_name)
    text_content = _decode_text(raw_bytes, source_name)

    if file_format == "csv":
        df = _load_csv_dataframe(text_content, source_name)
    else:
        df = _load_json_dataframe(text_content, source_name)

    validated_df = validate_columns(df, required_columns=required_columns)

    return LoadedDataset(
        dataframe=validated_df,
        source_name=source_name,
        file_format=file_format,
        raw_row_count=len(validated_df),
        columns=list(validated_df.columns),
    )
