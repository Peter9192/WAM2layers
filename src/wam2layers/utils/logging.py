"""Functionality related to logging."""

import logging
from functools import lru_cache


@lru_cache(10)
def log_once(logger, msg: str, level: int = logging.INFO):
    """Keep track of 10 different messages and then warn again.

    Adapted from: https://stackoverflow.com/a/66062313"""
    logger.log(level, msg)
