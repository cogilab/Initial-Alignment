import toml
from pathlib import Path

def load_config(config_path: Path | str) -> dict:
    """
    Loads a TOML configuration file.

    Args:
        config_path: Path to the TOML configuration file.

    Returns:
        A dictionary containing the configuration.
    """
    try:
        with open(config_path, 'r') as f:
            config = toml.load(f)
        return config
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return {}
    except toml.TomlDecodeError:
        print(f"Error: Could not decode TOML file at {config_path}")
        return {}
