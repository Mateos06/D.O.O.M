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

# Excel's "CSV" on Windows is cp1252 when it isn't UTF-8. It equals Latin-1 except for the
# euro sign, curly quotes and dashes, which Latin-1 would turn into invisible characters.
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")

# A number written with a decimal comma, with or without "." between thousands: "1.234,56".
_COMMA_NUMBER = r"[+-]?(?:\d+|\d{1,3}(?:\.\d{3})+)(?:,\d+)?"
# "1,234" alone could be 1.234 or 1234. "0,125", "12,5" and "1.234,567" could not.
_AMBIGUOUS_COMMA = r"[+-]?[1-9]\d{0,2},\d{3}"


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


def _decode(raw_data: bytes) -> str:
    """Decode the file with the first encoding that fits; Latin-1 accepts any bytes."""
    for encoding in _ENCODINGS[:-1]:
        try:
            return raw_data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_data.decode(_ENCODINGS[-1])


def _convert_decimal_commas(df: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns of decimal-comma numbers ("12,5") into numbers.

    Spreadsheets in much of Europe save CSVs this way, with ";" between columns. Left as
    text, such a column looks like free text and is silently dropped from every analysis.
    A column where every value fits "1,234" could also hold thousands, so it is converted
    only if another column of the same file shows that the comma is the decimal sign.
    """
    candidates: list[str] = []
    comma_is_decimal = False
    for column in df.columns:
        if not (
            pd.api.types.is_string_dtype(df[column]) or pd.api.types.is_object_dtype(df[column])
        ):
            continue
        values = df[column].dropna().astype(str).str.strip()
        # A few values settle it for most text columns, without scanning the whole file.
        if values.empty or not values.head(100).str.fullmatch(_COMMA_NUMBER).all():
            continue
        if not values.str.fullmatch(_COMMA_NUMBER).all():
            continue
        with_comma = values[values.str.contains(",", regex=False)]
        if with_comma.empty:
            continue
        candidates.append(column)
        if not with_comma.str.fullmatch(_AMBIGUOUS_COMMA).all():
            comma_is_decimal = True

    if not comma_is_decimal:
        return df
    return df.assign(
        **{
            column: pd.to_numeric(
                df[column]
                .astype("string")
                .str.strip()
                .str.replace(".", "", regex=False)
                .str.replace(",", ".", regex=False)
            ).astype(float)
            for column in candidates
        }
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
    text = _decode(raw_data)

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

    # In a comma-separated file the comma can't be the decimal sign
    return df if delimiter == "," else _convert_decimal_commas(df)


def load_and_profile(
    file: BinaryIO | bytes,
    *,
    max_bytes: int,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Load a CSV file and generate its dataset profile."""

    df = load_csv(file, max_bytes=max_bytes)

    profile = profile_dataset(df)

    return df, profile
