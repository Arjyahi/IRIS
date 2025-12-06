"""
Logging Utility Functions
Setup and configuration for logging across the IRIS system
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    console: bool = True,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup logging configuration for IRIS

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        console: Whether to log to console
        format_string: Optional custom format string

    Returns:
        Configured logger instance
    """
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Default format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Create formatter
    formatter = logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")

    # Get root logger
    logger = logging.getLogger("iris")
    logger.setLevel(numeric_level)

    # Remove existing handlers
    logger.handlers.clear()

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.info(f"Logging initialized at {level} level")
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name

    Args:
        name: Logger name (typically __name__ of the module)

    Returns:
        Logger instance
    """
    return logging.getLogger(f"iris.{name}")


class ProgressLogger:
    """Logger for tracking progress of long-running operations"""

    def __init__(self, name: str, total_steps: int):
        """
        Initialize ProgressLogger

        Args:
            name: Name of the operation
            total_steps: Total number of steps
        """
        self.logger = get_logger(name)
        self.name = name
        self.total_steps = total_steps
        self.current_step = 0
        self.start_time = datetime.now()

    def step(self, message: str = ""):
        """
        Log a single step

        Args:
            message: Optional message for this step
        """
        self.current_step += 1
        percentage = (self.current_step / self.total_steps) * 100

        elapsed = (datetime.now() - self.start_time).total_seconds()
        if self.current_step > 0:
            estimated_total = elapsed * (self.total_steps / self.current_step)
            remaining = estimated_total - elapsed
            time_str = f"ETA: {remaining:.1f}s"
        else:
            time_str = ""

        log_message = f"{self.name}: {self.current_step}/{self.total_steps} ({percentage:.1f}%) {time_str}"
        if message:
            log_message += f" - {message}"

        self.logger.info(log_message)

    def complete(self, message: str = ""):
        """
        Log completion

        Args:
            message: Optional completion message
        """
        elapsed = (datetime.now() - self.start_time).total_seconds()
        log_message = f"{self.name}: Completed in {elapsed:.2f}s"
        if message:
            log_message += f" - {message}"

        self.logger.info(log_message)


def log_exception(logger: logging.Logger, exception: Exception, context: str = ""):
    """
    Log an exception with context

    Args:
        logger: Logger instance
        exception: Exception to log
        context: Optional context string
    """
    if context:
        logger.error(f"{context}: {type(exception).__name__}: {str(exception)}", exc_info=True)
    else:
        logger.error(f"{type(exception).__name__}: {str(exception)}", exc_info=True)


def create_session_log(output_dir: str = "iris/outputs/logs") -> str:
    """
    Create a new session log file

    Args:
        output_dir: Directory for log files

    Returns:
        Path to created log file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = output_dir / f"iris_session_{timestamp}.log"

    return str(log_file)
