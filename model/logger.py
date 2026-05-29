import os
import logging
from datetime import datetime
from typing import Tuple, Optional, NoReturn, List, Union


def setup_logger(name, log_dir: Optional[str] = None,
                 log_level: Optional[int] = logging.INFO,
                 log2terminal: Optional[bool] = True) -> logging.Logger:
    """Return a Logger as configured.

      Parameters
      ----------
      log_dir : Optional[str], optional
        Specify a directory to save the produced logs, by default None. When
        not specified, the logs will only be printed onto the terminal.
      log_level : Optional[int], optional
        Specify the minimal level above which the logging info will be printed/saved.
      log2terminal : Optional[bool], optional
        Specify whether to print the logs onto terminal, by default True.
    """

    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    # Logging to terminal.
    if log2terminal:
        t_handler = logging.StreamHandler()
        t_handler.setLevel(log_level)
        t_handler.setFormatter(logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%d-%b-%y %H:%M:%S'))
        logger.addHandler(t_handler)

    # Logging to file.
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(
            log_dir, f"{logger.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        f_handler = logging.FileHandler(log_path)
        f_handler.setLevel(log_level)
        f_handler.setFormatter(logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%d-%b-%y %H:%M:%S'))
        logger.addHandler(f_handler)
        logger.info(f"Logs will be saved to {log_path}.")

    return logger
