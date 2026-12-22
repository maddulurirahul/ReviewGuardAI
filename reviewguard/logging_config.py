"""Logging setup for ReviewGuard AI.

Every module logs through ``logging.getLogger(__name__)``, which gives names
such as ``reviewguard.ollama_client``. All of those loggers are children of the
``reviewguard`` logger configured here, so one call to ``setup_logging`` sends
their messages to both the terminal and ``logs/reviewguard.log``.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from reviewguard.config import Settings

LOGGER_NAME = "reviewguard"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_LOG_BYTES = 1_000_000  # about 1 MB per file
BACKUP_COUNT = 3  # keep reviewguard.log.1 ... reviewguard.log.3


def setup_logging(settings: Settings) -> logging.Logger:
    """Configure logging once and return the ``reviewguard`` logger.

    It is safe to call this on every Streamlit rerun: handlers are only added
    the first time, so messages never appear twice.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(settings.log_level)
    logger.propagate = False  # do not also send records to Streamlit's root logger

    if logger.handlers:
        return logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 1) Terminal output
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2) Rotating log file (kept small so it never grows forever)
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.log_file,
            maxBytes=MAX_LOG_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        # A broken log folder must never stop the application from starting.
        logger.warning("Could not open log file %s: %s", settings.log_file, exc)

    logger.info("Logging started (level=%s, file=%s)", settings.log_level, settings.log_file)
    return logger
