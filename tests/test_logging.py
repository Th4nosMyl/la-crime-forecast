import logging

from src.common.logging import setup_logging


def test_setup_logging_sets_level() -> None:
    setup_logging(level="DEBUG")
    assert logging.getLogger().level == logging.DEBUG


def test_setup_logging_default_is_info() -> None:
    setup_logging()
    assert logging.getLogger().level == logging.INFO
