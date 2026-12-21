"""CSV loading and validation."""

import csv
import io
import re
from typing import BinaryIO

import pandas as pd

from doom.config import get_settings
from doom.contracts import DatasetProfile, DoomValidationError
from doom.data.profiler import profile_dataset
from doom.data.validator import validate_column_names

# Control bytes other than tab, LF and CR never appear in a text CSV. Searched with a
# compiled pattern: a Python loop over the bytes takes seconds on a 50 MB upload.
_CONTROL_BYTES = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _detect_delimiter(text: str) -> str:
    """Detect comma, semicolon or tab delimiters."""
    try:
        return (
            csv.Sniffer()
            .sniff(
                text[:65536],
                delimiters=",;\t",
            )
            .delimiter
        )

    except csv.Error:
        # Use the header if automatic detection fails
        header = next(
            (line for line in text.splitlines() if line.strip()),
            "",
        )

        return max(
            [",", ";", "\t"],
            key=lambda delimiter: len(next(csv.reader([header], delimiter=delimiter))),
        )


def _readable_size(n_bytes: int) -> str:
    """Format a byte count for messages, e.g. ``50 MB``."""
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.3g} MB"
    if n_bytes >= 1024:
        return f"{n_bytes / 1024:.3g} KB"
    return f"{n_bytes} bytes"


def load_csv(file: BinaryIO | bytes, *, max_bytes: int) -> pd.DataFrame:
    """Load a CSV file and validate its size, format and structure."""

    settings = get_settings()

    limit = min(
        max_bytes,
        settings.max_upload_mb * 1024 * 1024,
    )

    # Read the uploaded file
    try:
        if isinstance(file, bytes):
            raw_data = file
        else:
            if file.seekable():
                file.seek(0)

            raw_data = file.read(limit + 1)

    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise DoomValidationError(
            "The file could not be read.",
            "Please upload a CSV file.",
        ) from exc

    # Validate file type
    if not isinstance(raw_data, bytes):
        raise DoomValidationError(
            "Invalid file input.",
            "Upload a CSV file as bytes.",
        )

    # Validate file size
    if len(raw_data) > limit:
        raise DoomValidationError(
            f"The file is larger than the {_readable_size(limit)} limit.",
            "Upload a smaller CSV file, for example a sample of the rows.",
        )

    # Reject empty files
    if not raw_data:
        raise DoomValidationError(
            "The uploaded file is empty.",
            "Upload a CSV containing data.",
        )

    # Reject binary files
    binary_signatures = (
        b"%PDF-",
        b"PK\x03\x04",
        b"\x89PNG",
        b"\xff\xd8\xff",
        b"\x1f\x8b",
    )

    if raw_data.startswith(binary_signatures) or _CONTROL_BYTES.search(raw_data):
        raise DoomValidationError(
            "Binary file detected.",
            "Please upload a text CSV file.",
        )

    # Detect encoding
    try:
        text = raw_data.decode("utf-8-sig")

    except UnicodeDecodeError:
        text = raw_data.decode("latin-1")

    # Reject whitespace-only files
    if not text.strip():
        raise DoomValidationError(
            "The file is empty.",
            "Upload a CSV containing data.",
        )

    # Detect delimiter
    delimiter = _detect_delimiter(text)

    # Validate CSV structure and shape
    try:
        reader = csv.reader(
            io.StringIO(text),
            delimiter=delimiter,
            strict=True,
        )

        header = next(
            (row for row in reader if row),
            [],
        )

        # Reject duplicate column names before pandas renames them
        validate_column_names(header)

        expected_columns = len(header)

        # Validate column limit
        if expected_columns > settings.max_cols:
            raise DoomValidationError(
                f"The file has {expected_columns:,} columns; the limit is {settings.max_cols:,}.",
                "Remove the columns you don't need and upload the file again.",
            )

        row_count = 0

        for row in reader:
            if not row:
                continue

            # Reject inconsistent row lengths, naming the first bad line of the file
            if len(row) != expected_columns:
                raise DoomValidationError(
                    f"Line {reader.line_num} has {len(row)} "
                    f"{'value' if len(row) == 1 else 'values'}, but the header has "
                    f"{expected_columns} columns.",
                    "Check that line for a missing or extra separator, or an unclosed quote.",
                )

            row_count += 1

            # Validate row limit
            if row_count > settings.max_rows:
                raise DoomValidationError(
                    f"The file has more than {settings.max_rows:,} rows, the limit.",
                    "Upload a sample of the rows instead.",
                )

    except csv.Error as exc:
        raise DoomValidationError(
            "Invalid CSV structure.",
            "Check separators and quotation marks.",
        ) from exc

    # Read the validated CSV
    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            nrows=settings.max_rows + 1,
        )

    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise DoomValidationError(
            "Invalid CSV format.",
            "Check the CSV structure.",
        ) from exc

    # Check the resulting DataFrame
    if df.empty:
        raise DoomValidationError(
            "The dataset is empty.",
            "Include at least one data row.",
        )

    return df


def load_and_profile(
    file: BinaryIO | bytes,
    *,
    max_bytes: int,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Load a CSV file and generate its dataset profile."""

    df = load_csv(file, max_bytes=max_bytes)

    profile = profile_dataset(df)

    return df, profile
