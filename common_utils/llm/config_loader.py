import yaml
import os

config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')

with open(config_path, 'r') as f:
    config_data = yaml.safe_load(f)

__all__ = [
    'config_data'
]

