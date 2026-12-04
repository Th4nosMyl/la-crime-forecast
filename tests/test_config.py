import pytest

from src.common.config import load_config


def test_load_base_config() -> None:
    config = load_config("base")
    assert config["random_seed"] == 42
    assert config["log_level"] == "INFO"


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does_not_exist")
