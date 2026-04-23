import os
import sys
import threading
import inspect
import json

from .utils import load_env
load_env()

from enum import Enum
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List, Callable

from loguru import logger
from deepresearch import ROOT_PATH

# Global state management
_logging_initialized = False
_logger_registry: Dict[str, Any] = {}
_handler_ids: Dict[str, list] = {}
_lock = threading.Lock()
_global_settings = {}


DEFAULT_CONSOLE_FORMAT = (  
    "<green>{time:HH:mm:ss}</green>"
    "| <yellow>{process}</yellow>:<yellow>{thread}</yellow>"
    "| <level>{level: <6}</level>"  
    "| <cyan>{name: <16}</cyan>:<cyan>{function: <10}</cyan>:<cyan>{line: >4}</cyan> - <level>{message}</level>"  
)  
DEFAULT_FILE_FORMAT = (
    "{time:YY-MM-DD HH:mm:ss}"
    "| {process}:{thread}"
    "| {level: <6}"
    "| {name}:{function}:{line} - {message}"
)

def init_logging(app_name: Optional[str] = None, console_level: str = "INFO", 
                max_log_size: str = "50 MB", backup_count: int = 1000,
                log_dir: Optional[Path] = None, rotation_time: Optional[str] = None) -> None:
    """
    Initialize loguru logging system once for the entire application.
    Call this once at the start of your main application.

    Args:
        app_name: Application name for log files. If None, uses 'app'.
        console_level: Logging level for console output. Default is "INFO".
        max_log_size: Maximum log file size before rotation. Default is "50 MB".
        backup_count: Number of backup files to keep. Default is 1000.
        log_dir: Custom log directory. If None, uses 'logs' subdirectory.
        rotation_time: Time-based rotation (e.g., "1 day", "1 week"). If None, uses size-based.
    """
    global _logging_initialized, _global_settings

    with _lock:
        if _logging_initialized:
            return

        # Remove default handler
        logger.remove()

        # Determine app name for log files
        if not app_name:
            # Get the script name being executed
            app_name = sys.argv[0]
        else:
            app_name = os.path.basename(app_name)

        app_name = os.path.basename(app_name)
        if app_name.endswith('.py'):
            app_name = os.path.splitext(app_name)[0]

        timestamp = datetime.now().strftime('%y%m%d_%H%M%S')
        log_dir = Path(os.getenv("LOG_DIR", "logs"))
        if not log_dir.is_absolute():
            log_dir = ROOT_PATH / log_dir

        # Set up log directory
        log_dir = log_dir / f"{app_name}_{timestamp}"

        log_dir.mkdir(parents=True, exist_ok=True)

        # Configure file handlers
        rotation_config = rotation_time if rotation_time else max_log_size

        # Store global settings
        _global_settings = {
            "log_dir": log_dir,
            "max_log_size": max_log_size,
            "backup_count": backup_count,
            "rotation_config": rotation_config,
            "app_name": app_name
        }

        # Configure console handler
        console_handler_id = logger.add(
            sys.stdout,
            level=console_level,
            format=DEFAULT_CONSOLE_FORMAT,
            colorize=True,
            backtrace=True,
            diagnose=True
        )

        # Info and above handler
        info_handler_id = logger.add(
            log_dir / "log_info.log",
            level="INFO",
            format=DEFAULT_FILE_FORMAT,
            rotation=rotation_config,
            retention=backup_count,
            backtrace=True,
            diagnose=True
        )

        # Debug only handler
        debug_handler_id = logger.add(
            log_dir / "log_debug.log",
            level="DEBUG",
            format=DEFAULT_FILE_FORMAT,
            rotation=rotation_config,
            retention=backup_count,
            # filter=lambda record: record["level"].name == "DEBUG",
            backtrace=True,
            diagnose=True
        )

        # Store handler IDs for management
        _handler_ids["global"] = [console_handler_id, info_handler_id, debug_handler_id]

        _logging_initialized = True

        # Log initialization messages
        logger.bind(name="logging_init").info(f"Logging initialized: console (level: {console_level})")
        logger.bind(name="logging_init").info(f"Info log file: {log_dir / 'root_info.log'}")
        logger.bind(name="logging_init").info(f"Debug log file: {log_dir / 'root_debug.log'}")
        logger.bind(name="logging_init").info(f"Log rotation: {rotation_config}, retention: {backup_count}")


def get_logger(name: Optional[str] = None):
    """
    Get an logger bound to a specific name/module.

    Args:
        name: Logger name (usually __file__ from calling module).

    Returns:
        logger object
    """
    if not _logging_initialized:
        init_logging()

    # Use filename as logger name if a file path is provided
    name = "main" if not name else name
    if os.path.sep in name:
        # Remove file extension
        name_without_ext = os.path.splitext(name)[0]
        project_src_dir = str(ROOT_PATH) + os.sep
        relative_name = name_without_ext.replace(str(project_src_dir), "")
        name = relative_name.replace(os.sep, ".")

    # Create enhanced logger
    if name in _logger_registry:
        return _logger_registry[name]

    new_logger = logger.bind(name=name)

    # Store in registry for management
    with _lock:
        _logger_registry[name] = new_logger

    return new_logger