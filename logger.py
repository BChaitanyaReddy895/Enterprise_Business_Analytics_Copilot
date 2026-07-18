"""
Logging module for Enterprise Business Analytics Copilot.

Provides a centralized logging factory so every module gets a consistently
configured logger that writes to both console and a rotating log file.
"""

import logging
from logging.handlers import RotatingFileHandler

from config import LOG_FILE, LOG_FORMAT, LOG_DATE_FORMAT, LOG_MAX_BYTES, LOG_BACKUP_COUNT


def _configure_root_logger() -> None:
    """Configure the root logger once with console and file handlers."""
    root = logging.getLogger()
    if root.handlers:
        return  # already configured

    root.setLevel(logging.DEBUG)
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # Console handler — INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # Rotating file handler — DEBUG and above
    file_handler = RotatingFileHandler(
        filename=str(LOG_FILE),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


# Configure once at module import
_configure_root_logger()


def get_logger(name: str) -> logging.Logger:
    """Return a named logger that inherits the root configuration.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger` instance.
    """
    return logging.getLogger(name)
