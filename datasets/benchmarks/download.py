"""Download and prepare the D.O.O.M. benchmark datasets."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

WINE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
QUALITY_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
)

WINE_COLUMNS = [
    "class",
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315",
    "proline",
]
QUALITY_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "quality",
]


def _download(url: str) -> bytes:
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    except OSError as exc:
        raise RuntimeError(f"Could not download {url}: {exc}") from exc
    if not data:
        raise RuntimeError(f"Download returned no data: {url}")
    return data


def _valid(frame: pd.DataFrame, columns: list[str], rows: int) -> bool:
    return (
        len(frame) == rows
        and list(frame.columns) == columns
        and all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes)
        and bool(np.isfinite(frame.to_numpy(dtype=float)).all())
    )


def _valid_cache(destination: Path, columns: list[str], rows: int, sep: str) -> bool:
    try:
        return _valid(pd.read_csv(destination, sep=sep), columns, rows)
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return False


def _write_csv(frame: pd.DataFrame, destination: Path, sep: str) -> None:
    with TemporaryDirectory(dir=destination.parent) as directory:
        path = Path(directory) / destination.name
        frame.to_csv(path, sep=sep, index=False)
        path.replace(destination)


def download_wine(output_dir: Path) -> Path:
    destination = output_dir / "wine.csv"
    if _valid_cache(destination, WINE_COLUMNS, 178, ","):
        return destination

    frame = pd.read_csv(BytesIO(_download(WINE_URL)), header=None)
    if len(frame.columns) != len(WINE_COLUMNS):
        raise RuntimeError("Wine download has an unexpected number of columns.")
    frame.columns = WINE_COLUMNS
    if not _valid(frame, WINE_COLUMNS, 178):
        raise RuntimeError("Wine download must contain 178 rows of finite numeric values.")
    _write_csv(frame, destination, ",")
    return destination


def download_white_wine(output_dir: Path) -> Path:
    destination = output_dir / "winequality-white.csv"
    if _valid_cache(destination, QUALITY_COLUMNS, 4898, ";"):
        return destination

    frame = pd.read_csv(BytesIO(_download(QUALITY_URL)), sep=";")
    if not _valid(frame, QUALITY_COLUMNS, 4898):
        raise RuntimeError("White Wine Quality download has unexpected columns, rows or values.")
    _write_csv(frame, destination, ";")
    return destination


def main() -> int:
    output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        wine = download_wine(output_dir)
        quality = download_white_wine(output_dir)
    except (
        RuntimeError,
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise SystemExit(f"Benchmark download failed: {exc}") from exc
    print(f"Ready: {wine}")
    print(f"Ready: {quality}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
