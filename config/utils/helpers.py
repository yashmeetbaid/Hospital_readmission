"""
helpers.py
----------
Shared utility functions used across the project.
Includes path management, timing, data I/O, and reproducibility helpers.
"""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger(__name__)


# ──────────────────────────────────────────────
# Path Utilities
# ──────────────────────────────────────────────

def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_root() -> Path:
    """Return absolute path to the project root directory."""
    return Path(__file__).resolve().parents[2]


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set random seed for numpy and Python for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    log.debug(f"Random seed set to {seed}")


# ──────────────────────────────────────────────
# Timing Utilities
# ──────────────────────────────────────────────

@contextmanager
def timer(label: str = "Operation"):
    """Context manager to time a block of code."""
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        log.info(f"[{label}] completed in {elapsed:.2f}s")


def timeit(func: Callable) -> Callable:
    """Decorator to log execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        log.info(f"[{func.__name__}] executed in {elapsed:.2f}s")
        return result
    return wrapper


# ──────────────────────────────────────────────
# Data I/O
# ──────────────────────────────────────────────

def save_json(data: Any, path: str | Path) -> None:
    """Save a Python object as a JSON file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    log.debug(f"JSON saved to {path}")


def load_json(path: str | Path) -> Any:
    """Load a JSON file into a Python object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame to CSV."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    log.info(f"DataFrame ({df.shape}) saved to {path}")


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    df = pd.read_csv(path)
    log.info(f"DataFrame loaded from {path} — shape: {df.shape}")
    return df


# ──────────────────────────────────────────────
# Data Inspection
# ──────────────────────────────────────────────

def dataframe_summary(df: pd.DataFrame) -> dict:
    """
    Return a summary dictionary of a DataFrame.

    Returns:
        dict with shape, dtypes, null counts, and duplicate count.
    """
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "null_counts": df.isnull().sum().to_dict(),
        "null_percent": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def hash_dataframe(df: pd.DataFrame) -> str:
    """Return an MD5 hash of DataFrame contents (for change detection)."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values).hexdigest()


# ──────────────────────────────────────────────
# Formatting
# ──────────────────────────────────────────────

def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a float (0-1) as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_metric(name: str, value: float, decimals: int = 4) -> str:
    """Format a metric for logging."""
    return f"{name}: {value:.{decimals}f}"


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text for display purposes."""
    return text if len(text) <= max_length else text[:max_length] + "..."
