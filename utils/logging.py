"""Shared console logging configuration for model evaluations."""

import logging


def build_console_handler() -> logging.StreamHandler:
    """Build the console handler used by model evaluation scripts."""
    return logging.StreamHandler()
