from pathlib import Path
from typing import Any

import yaml

def load_yaml_config(file_path: str) -> dict[str, Any]:
    """
    Load a YAML configuration file and return its contents as a dictionary.

    Parameters
    ----------
    file_path:
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Configuration values loaded from the YAML file.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.

    ValueError
        If the YAML file is empty or does not contain a dictionary.
    """

    config_path = Path(file_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file was not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration file must contain a YAML dictionary: {config_path}"
        )

    return config