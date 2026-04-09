"""
logger.py
---------
Centralized Loguru logger setup for the entire project.
Reads configuration from logging_config.yaml and config.yaml.
"""

import sys
from pathlib import Path

import yaml
from loguru import logger

_LOGGING_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "logging_config.yaml"
_initialized = False


def setup_logger(config_path: str | Path = _LOGGING_CONFIG_PATH) -> None:
    """
    Configure Loguru logger from logging_config.yaml.
    Safe to call multiple times (idempotent).

    Args:
        config_path: Path to logging_config.yaml.
    """
    global _initialized
    if _initialized:
        return

    config_path = Path(config_path)
    config = {}
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f).get("logging", {}).get("handlers", {})

    # Remove default loguru handler
    logger.remove()

    # Console handler
    console_cfg = config.get("console", {})
    if console_cfg.get("enabled", True):
        logger.add(
            sys.stdout,
            level=console_cfg.get("level", "INFO"),
            format=console_cfg.get(
                "format",
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            ),
            colorize=console_cfg.get("colorize", True),
        )

    # File handler
    file_cfg = config.get("file", {})
    if file_cfg.get("enabled", True):
        log_path = Path(file_cfg.get("path", "logs/app.log"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_path),
            level=file_cfg.get("level", "DEBUG"),
            format=file_cfg.get("format", "{time} | {level} | {name}:{function}:{line} - {message}"),
            rotation=file_cfg.get("rotation", "10 MB"),
            retention=file_cfg.get("retention", "30 days"),
            compression=file_cfg.get("compression", "zip"),
            enqueue=file_cfg.get("enqueue", True),
        )

    # Error file handler
    error_cfg = config.get("error_file", {})
    if error_cfg.get("enabled", True):
        error_path = Path(error_cfg.get("path", "logs/error.log"))
        error_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(error_path),
            level="ERROR",
            format=error_cfg.get("format", "{time} | {level} | {name}:{function}:{line} - {message}"),
            rotation=error_cfg.get("rotation", "5 MB"),
            retention=error_cfg.get("retention", "60 days"),
            compression=error_cfg.get("compression", "zip"),
        )

    _initialized = True
    logger.info("Logger initialized successfully.")


def get_logger(name: str = __name__):
    """
    Return a bound logger with a module name context.

    Args:
        name: Module or component name to bind.

    Returns:
        Loguru logger with bound context.

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("Starting data ingestion...")
    """
    setup_logger()
    return logger.bind(module=name)


# Auto-initialize when module is imported
setup_logger()
