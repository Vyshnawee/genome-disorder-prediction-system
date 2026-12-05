"""Safe CSV and Excel file parsing and schema validation for batch prediction."""

from io import BytesIO
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import pandas as pd
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.data_ingestion import FEATURE_COLUMNS  # noqa: E402
from ..schemas.prediction import BatchRowError, PredictionInput  # noqa: E402


ALLOWED_EXTENSIONS = {".csv", ".xlsx"}


def parse_batch_upload(
    filename: str,
    content: bytes,
    max_bytes: int,
) -> Tuple[List[Tuple[int, PredictionInput]], List[BatchRowError], int]:
    """Validate uploaded CSV/XLSX bytes, check required columns, and validate each row."""
    if not filename:
        raise ValueError("Uploaded file must have a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Only .csv and .xlsx files are allowed.")

    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")

    if len(content) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"Uploaded file exceeds maximum allowed size of {max_mb} MB.")

    buffer = BytesIO(content)
    try:
        if ext == ".csv":
            df = pd.read_csv(buffer)
        else:
            df = pd.read_excel(buffer, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Unable to parse uploaded file: {exc}") from exc

    if df.empty:
        raise ValueError("Uploaded file contains no data rows.")

    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    valid_rows: List[Tuple[int, PredictionInput]] = []
    errors: List[BatchRowError] = []

    for idx, row in df.iterrows():
        row_num = int(idx) + 2  # Account for 1-based spreadsheet row including header
        row_payload: Dict[str, Any] = {}
        for col in FEATURE_COLUMNS:
            val = row[col]
            if pd.isna(val):
                row_payload[col] = None
            else:
                row_payload[col] = val

        if "patient_reference" in df.columns and not pd.isna(row["patient_reference"]):
            row_payload["patient_reference"] = str(row["patient_reference"]).strip()

        try:
            validated = PredictionInput(**row_payload)
            valid_rows.append((row_num, validated))
        except ValidationError as exc:
            err_msgs = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            )
            errors.append(BatchRowError(row_number=row_num, error=err_msgs))

    return valid_rows, errors, int(len(df))
