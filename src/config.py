"""
Configuration management using YAML.
"""

import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration class for easy access to config values."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        
        # Create nested config objects
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def __getitem__(self, key):
        return self._config[key]
    
    def __repr__(self):
        return f"Config({self._config})"
    
    def to_dict(self):
        """Convert config back to dictionary."""
        return self._config


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Config object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def save_config(config: Config, save_path: str):
    """
    Save configuration to YAML file.
    
    Args:
        config: Config object
        save_path: Path to save YAML file
    """
    with open(save_path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, indent=2)


def merge_configs(default_config: Config, override_config: Dict[str, Any]) -> Config:
    """
    Merge default config with override values.
    
    Args:
        default_config: Default configuration
        override_config: Override values
        
    Returns:
        Merged config
    """
    merged = default_config.to_dict()
    
    def update_dict(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                update_dict(d[k], v)
            else:
                d[k] = v
    
    update_dict(merged, override_config)
    return Config(merged)


if __name__ == "__main__":
    # Test config loading
    config_path = "config/default_config.yaml"
    
    if Path(config_path).exists():
        config = load_config(config_path)
        print("✓ Config loaded successfully")
        print(f"Task: {config.data.task}")
        print(f"Model: {config.model.name}")
        print(f"Epochs: {config.training.epochs}")
        print(f"Batch size: {config.training.batch_size}")
    else:
        print(f"⚠ Config file not found: {config_path}")
