import io
import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from rapidocr_onnxruntime import RapidOCR
from xlrd.biffh import XLRDError

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_FILE_SIZE_BYTES = 25 * 1024 * 1024
MAX_CONTEXT_CHARS = 16_000
MAX_DOCUMENT_CHARS = 12_000
MAX_PDF_PAGES = 100
MAX_IMAGE_PIXELS = 25_000_000
MIN_CATEGORY_GROUP_SIZE = 5
MAX_CATEGORY_VALUES = 20


class DataFileError(ValueError):
    pass


@lru_cache(maxsize=1)
def _get_ocr_engine() -> RapidOCR:
    return RapidOCR()


def _format_number(value: float) -> str:
    return f"{value:.5g}"


def _is_identifier_column(column_name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", column_name.lower())
    return (
        normalized in {"id", "userid", "customerid"}
        or normalized.endswith("id")
        or any(
            term in normalized
            for term in (
                "email",
                "phone",
                "mobile",
                "ssn",
                "socialsecurity",
                "postal",
                "zipcode",
                "address",
                "name",
                "account",
                "identifier",
                "birth",
                "dob",
                "tax",
                "passport",
                "national",
                "license",
                "date",
                "gender",
                "race",
                "ethnicity",
                "marital",
                "medical",
                "diagnosis",
                "patient",
                "religion",
            )
        )
    )


def summarize_dataframe(frame: pd.DataFrame, label: str) -> str:
    if frame.empty:
        return f"{label}: no rows or columns were found."

    lines = [
        f"Aggregate summary for {label}",
        f"Rows: {len(frame)}",
        f"Columns: {len(frame.columns)}",
        "Column profiles (raw row values are not included):",
    ]

    for column in frame.columns:
        series = frame[column]
        try:
            distinct_count = series.nunique(dropna=True)
        except TypeError:
            distinct_count = "unavailable"
        lines.append(
            f"- {column} | type: {series.dtype} | missing: {int(series.isna().sum())} "
            f"| distinct: {distinct_count}"
        )

        if (
            not pd.api.types.is_numeric_dtype(series)
            and not _is_identifier_column(str(column))
            and isinstance(distinct_count, int)
            and 1 < distinct_count <= MAX_CATEGORY_VALUES
        ):
            category_counts = series.value_counts(dropna=True)
            visible_counts = category_counts[category_counts >= MIN_CATEGORY_GROUP_SIZE]
            if not visible_counts.empty:
                distribution = ", ".join(
                    f"{category}: {int(count)}"
                    for category, count in visible_counts.items()
                )
                lines.append(f"  aggregate category counts (groups under 5 suppressed): {distribution}")

        if (
            pd.api.types.is_numeric_dtype(series)
            and not _is_identifier_column(str(column))
            and int(series.count()) >= 5
        ):
            stats = series.agg(["mean", "median", "std"])
            lines.append(
                f"  aggregate statistics (n={int(series.count())}): "
                f"mean={_format_number(stats['mean'])}, "
                f"median={_format_number(stats['median'])}, "
                f"std={_format_number(stats['std'])}"
            )

    return "\n".join(lines)


def _json_to_dataframe(content: bytes) -> pd.DataFrame:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DataFileError(f"Invalid JSON: {error}") from error

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = next(
            (
                value
                for value in payload.values()
                if isinstance(value, list) and value and all(isinstance(item, dict) for item in value)
            ),
            [payload],
        )
    else:
        raise DataFileError("JSON must contain an object or an array.")

    if records and all(isinstance(item, dict) for item in records):
        return pd.json_normalize(records, sep=".")
    return pd.DataFrame({"value": records})


def _extract_image_text(content: bytes) -> str:
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise DataFileError("Image is too large to process safely.")
            image.load()
            image_array = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise DataFileError(f"Could not read image: {error}") from error

    try:
        result, _ = _get_ocr_engine()(image_array)
    except (RuntimeError, ValueError) as error:
        raise DataFileError(f"Local OCR failed: {error}") from error

    text = "\n".join(line[1] for line in (result or []))
    if not text.strip():
        raise DataFileError("No readable text was found in the image.")
    return text


def _extract_document_text(extension: str, content: bytes) -> str:
    if extension == ".txt":
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise DataFileError("Text files must use UTF-8 encoding.") from error

    if extension == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
        except (PdfReadError, OSError, ValueError) as error:
            raise DataFileError(f"Could not read PDF: {error}") from error
        if reader.is_encrypted:
            raise DataFileError("Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DataFileError(f"PDFs are limited to {MAX_PDF_PAGES} pages.")
        try:
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except (PdfReadError, OSError, ValueError) as error:
            raise DataFileError(f"Could not extract PDF text: {error}") from error

    if extension == ".docx":
        try:
            document = Document(io.BytesIO(content))
        except (OSError, ValueError, PackageNotFoundError, zipfile.BadZipFile) as error:
            raise DataFileError(f"Could not read Word document: {error}") from error
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        table_rows = [
            " | ".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        ]
        return "\n".join([*paragraphs, *table_rows])

    if extension in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        return _extract_image_text(content)

    raise DataFileError(f"Unsupported file type: {extension or '(no extension)'}")


def process_uploaded_file(
    file_name: str,
    content: bytes,
    label: str = "Uploaded file",
) -> str:
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DataFileError("Files are limited to 10 MB each.")
    if not content:
        raise DataFileError("The uploaded file is empty.")

    extension = Path(file_name).suffix.lower()
    if extension == ".csv":
        try:
            frame = pd.read_csv(io.BytesIO(content), low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as error:
            raise DataFileError(f"Could not read CSV: {error}") from error
        return summarize_dataframe(frame, f"{label} CSV table")

    if extension in {".xlsx", ".xls"}:
        try:
            sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            XLRDError,
            pd.errors.ParserError,
            zipfile.BadZipFile,
        ) as error:
            raise DataFileError(f"Could not read spreadsheet: {error}") from error
        return "\n\n".join(
            summarize_dataframe(frame, f"{label} spreadsheet sheet {index}")
            for index, frame in enumerate(sheets.values(), start=1)
        )

    if extension == ".json":
        return summarize_dataframe(_json_to_dataframe(content), f"{label} JSON table")

    extracted_text = _extract_document_text(extension, content).strip()
    if not extracted_text:
        raise DataFileError(
            "No extractable text was found. Scanned PDFs need text OCR before upload."
            if extension == ".pdf"
            else "No text was found in the file."
        )

    truncated = len(extracted_text) > MAX_DOCUMENT_CHARS
    extracted_text = extracted_text[:MAX_DOCUMENT_CHARS]
    note = "\n[Extracted text truncated to fit the analysis context.]" if truncated else ""
    return f"Extracted text from {label} ({extension[1:].upper()}):\n{extracted_text}{note}"


def combine_contexts(contexts: list[str]) -> str:
    combined = "\n\n---\n\n".join(contexts)
    if len(combined) <= MAX_CONTEXT_CHARS:
        return combined
    return combined[:MAX_CONTEXT_CHARS] + "\n[Additional uploaded context omitted due to size.]"
