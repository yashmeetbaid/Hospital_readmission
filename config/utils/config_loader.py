"""
config_loader.py
----------------
Loads and provides access to the global YAML configuration.
Supports dot-notation access and environment variable overrides.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Load .env file at import time
load_dotenv()

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
_config_cache: dict | None = None


def load_config(config_path: str | Path = _CONFIG_PATH) -> dict:
    """
    Load the YAML config file. Results are cached after first load.

    Args:
        config_path: Path to config.yaml. Defaults to project root config.

    Returns:
        dict: Parsed configuration dictionary.
    """
    global _config_cache
    if _config_cache is not None:
        return _config_cache

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    _config_cache = config
    return config


def get(key_path: str, default: Any = None) -> Any:
    """
    Retrieve a config value using dot-notation key path.

    Args:
        key_path: Dot-separated path e.g. "models.advanced.params.n_estimators"
        default:  Value to return if the key is not found.

    Returns:
        The config value, or default if not found.

    Example:
        >>> get("models.advanced.name")
        'XGBoost'
    """
    config = load_config()
    keys = key_path.split(".")
    value = config
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    return value


def get_path(key_path: str) -> Path:
    """
    Retrieve a config value as an absolute Path, resolved from project root.

    Args:
        key_path: Dot-separated path to a directory/file config value.

    Returns:
        Resolved absolute Path.
    """
    project_root = Path(__file__).resolve().parents[2]
    relative = get(key_path)
    if relative is None:
        raise KeyError(f"Config key not found: {key_path}")
    return project_root / relative


def reload_config() -> dict:
    """Force reload config from disk (clears cache)."""
    global _config_cache
    _config_cache = None
    return load_config()
